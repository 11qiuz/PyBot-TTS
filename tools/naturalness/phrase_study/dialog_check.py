"""W65b. Use the actual reference articulation clock to measure tone shapes."""

from __future__ import annotations
from dataclasses import replace
import numpy as np
from ..c0_dynamics.corpus import read
from ..source_study import delivery, ear, pauses, scenes
from . import study as st, lines, panel, dialog as d

NAME = "dialog_check"
MODULES = (*d.MODULES, NAME)


def tag(record=False):
    d.tag()
    return st.lock(
        NAME,
        MODULES,
        record,
        (*lines.inputs(), ear.LIB, scenes.INDEX, st.DOCS / "dialog-lock.json"),
    )


def on_clock(x, reference):
    if np.any(np.diff(x.pos) < 0.0) or np.any(np.diff(reference.pos) < 0.0):
        raise ValueError("Nonmonotone correspondence")
    if np.array_equal(x.pos, reference.pos):
        return replace(x, pos=np.arange(len(x.pos), dtype=float))
    # Map the two performances through their common W61 coordinates. For
    # the final nearest-frame lookup enforce exact correspondence at ends.
    ids, first, count = np.unique(reference.pos, return_index=True, return_counts=True)
    p = np.interp(x.pos, ids, first + 0.5 * (count - 1))
    return replace(x, pos=p)


def compare(sp, uid):
    a, s = d.prepare(sp, uid)
    c = a.plan.control
    hz = np.median(c.f0_hz[c.voiced])
    data, pcm = {}, {}
    ref = None
    for key, style in d.ARMS.items():
        t, y, z, r = d.show_case(a, s, key, sp, uid)
        h = r.receipt
        item = t.item
        pcm[key] = h["sha256"]
        if key == "old" and uid in ("original", "unchanged", "sound"):
            old = read(lines.INDEX)["cases"][sp][d.ALIAS.get(uid, uid)].get("w61")
            if old and old != pcm[key]:
                raise ValueError("Unexpected W61c take")
        bad, n = delivery.verify_tone(a.plan, item, a.words)
        if bad or h["notice"]:
            raise ValueError("Unexpected tone or pause change")
        x = ear.detect(y, item, a.words, hz)
        if ref is None:
            ref = x
            points = ear.anchors(item.spans, a.words, x.voice)
            baseline = item.spans
        if not style.pace and not np.array_equal(item.spans, baseline):
            raise ValueError("Changed clock")
        gesture = [
            i
            for i, b in enumerate(s.score.beats)
            if b.action.kind == "warn" and not b.action.distance
        ]
        data[key] = dict(
            measurement=ear.match(on_clock(x, ref), ref, points),
            commands=n,
            violations=bad,
            duration=len(z.y) / 24.0,
            automatic=t.automatic,
            forced=t.explicit,
            samples=item.spans.tolist(),
            words=x.words[:, :5].tolist(),
            warn=x.words[gesture, :2].tolist(),
            events=[pauses.info(z.y, e) for e in z.events],
            characters=[q["char"] for q in h["units"]],
        )
    if uid == "unchanged" and len(set(pcm.values())) != 1:
        raise ValueError("Idle scene changed")
    return dict(pcm=pcm, scores=data)


if __name__ == "__main__":
    panel.main(NAME, tag, d.CASES, compare, d.summary, d.show)
