"""Bound the quiet closure counted against an explicit post-pause word length."""

from __future__ import annotations
from copy import copy
from dataclasses import replace, is_dataclass
import numpy as np
from ..register_study import aspirate, pressure
from ..source_study import rests
from ..harmonic_study import examples as ex, performance as pf, mixture

STOPS = ("t", "d", "k", "g", "p", "b", "j", "q", "zh", "ch", "z", "c")


def quiet_prefix(item, y, a, m, rise):
    """Control and generated amplitude must agree. Keep at least 20 ms before release."""
    c = item.src.control
    db = pressure.db(mixture.power(item.src))
    rms = rests.frame_rms(y, len(c.voiced))
    ok = (~c.voiced) & (db < np.percentile(db, 90) - 38.0) & (rms < 10.0 ** (-46.0 / 20))
    stop = a
    while stop < min(m, rise - 4) and ok[stop]:
        stop += 1
    return stop


def move(plan, script, policy):
    if policy not in ("native", "onset"):
        raise ValueError("字长计时方式无效")
    if policy == "native":
        return plan, []
    a = plan.plan
    rests_after = {q.after for q in script.speech.rests if q.samples > 0}
    requested = [
        q.first for q in script.lengths if not q.nucleus and q.first and q.first in rests_after
    ]
    if not requested:
        return plan, []
    t = a.stage.t.copy()
    true = plan.spans.copy()
    active = plan.current
    y = ex.render(active.src)
    logs = []
    for k in requested:
        word = a.words[k]
        lo, m = map(int, t[k, :2])
        if t[k - 1, 2] >= lo or word["onset"] not in STOPS:
            continue
        gate = aspirate.locate(active.src, a.words, t, k, STOPS)
        if gate is None:
            continue
        new = quiet_prefix(active, y, lo, m, gate.rise)
        if new <= lo or new > true[k, 1]:
            continue
        t[k, 0] = new
        true[k, 0] = max(new, true[k, 0])
        logs.append(
            dict(
                unit=int(k) + 1,
                before=lo,
                after=new,
                shift_ms=(new - lo) * 5,
                release=int(gate.rise),
            )
        )
    if not logs:
        return plan, []
    if np.any(np.diff(t.ravel()) < 0) or np.any(np.diff(true.ravel()) < 0):
        raise ValueError("Nonmonotone boundary")
    if is_dataclass(a.stage):
        stage = replace(a.stage, t=t)
    else:
        stage = copy(a.stage)
        stage.t = t
    # No emission is cut here. The existing W60 and W68 mechanisms decide
    # which voiced frames may move and which quiet interior may be edited.
    return (
        replace(
            plan, plan=replace(a, stage=stage), spans=true, current=pf.time(active.src, true)
        ),
        logs,
    )
