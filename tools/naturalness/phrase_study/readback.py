"""W67b. Is a vowel's pitched core unavailable or is the detector out of range?"""

from __future__ import annotations
from dataclasses import replace
import numpy as np
from scipy.signal import butter, sosfiltfilt
from ..c0_dynamics.control import HOP, SR
from ..c0_dynamics.coherence import correlations
from ..c0_dynamics.corpus import read
from ..c0_dynamics.public import pcm_hash
from ..source_study import ear
from . import study as st, drama as d, actor, panel, probe, states, comb

NAME = "readback"
MODULES = (*d.MODULES, "comb", NAME)
RECORD = st.DOCS / "drama.json"
ARMS = ("baseline", *comb.MODES)
VOICES = ("all", *st.SP)


def tag(record=False):
    d.tag()
    return st.lock(NAME, MODULES, record, (RECORD, ear.LIB))


def widen(y, x):
    # Same signal, correlation, threshold and lag tolerance as alternate.
    # The returned answer is independent of the synthesizer command.
    a = sosfiltfilt(butter(3, (95.0, 3650.0), fs=SR, btype="bandpass", output="sos"), y)
    t = (np.arange(len(x.pitch)) * HOP + HOP // 2).clip(0, len(y) - 1)
    w = 1152
    z = np.pad(a, w // 2)[t[:, None] + np.arange(w)]
    q = correlations(z, np.full(len(z), w), 421)
    local = (q[:, 1:-1] > q[:, :-2]) & (q[:, 1:-1] >= q[:, 2:])

    def measure(start):
        score = np.where(local & (np.arange(1, q.shape[1] - 1) >= start), q[:, 1:-1], -1.0)
        top = score.max(1)
        lag = np.argmax(score >= top[:, None] - 0.035, axis=1) + 1
        return np.where(top >= 0.55, SR / lag, 0.0)

    if not np.array_equal(measure(48), x.alt):
        raise ValueError("Detector drift")
    return measure(36)


def compare(sp, uid):
    a, s, t = d.prepare(sp, uid)
    c = a.plan.control
    hz = np.median(c.f0_hz[c.voiced])
    req = read(RECORD)["pcm"][st.key(sp, uid)]
    q, x = states.apply(a, s, t, 1.16)
    points = ear.anchors(t.item.spans, a.words, t.item.src.control.voiced)
    scores, pcm = {}, {}
    for k in ARMS if uid in d.CRY else ("baseline", "off"):
        item = t.item if k == "baseline" else comb.adjust(q.item, x, 1.16, k)
        y, z = actor.emit(s, replace(t, item=item), True)
        out = ear.detect(y, item, a.words, hz)
        wide = widen(y, out)
        pcm[k] = pcm_hash(z.y)
        if k in ("baseline", "off") and pcm[k] != req["off" if k == "baseline" else "bounded"]:
            raise ValueError("Did not reproduce W67a")
        if k == "baseline":
            reference = out
            old_wide = wide
        if k == "off":
            dry = out
            orig = probe.shares(item.src)
        here = out if k == "baseline" else dry
        h, n, w = probe.shares(item.src)
        if k == "baseline":
            old = h, n, w
        else:
            old = orig
        if not np.allclose(w, old[2], atol=1.0e-14, rtol=1.0e-7):
            raise ValueError("Changed total power")
        if k == "low":
            low = h
        if k == "matched_low":
            matched = h
        if k in ("flat", "uniform", "matched_high") and not np.allclose(
            matched if k == "matched_high" else low, h, rtol=1.0e-7, atol=1.0e-14
        ):
            raise ValueError("Inconsistent voice and air power in matched treatments")
        if k == "swap" and not np.allclose(old[0], h, rtol=1.0e-7, atol=1.0e-14):
            raise ValueError("Unbalanced redistribution")
        r = ear.match(replace(out, pos=np.arange(len(out.pos))), reference, points)
        active = reference.voice & (reference.level > -22.0)
        hi = active & (out.command > 500.0)

        def error(f):
            return (f <= 0) | (abs(ear.st(f) - ear.st(out.command)) > 1.5)

        motion = ear.movement(ear.sampled(old_wide, points), ear.sampled(wide, points))
        v = error(out.alt)
        j = error(wide)
        scores[k] = dict(
            **{
                m: r[m]
                for m in (
                    "pairs",
                    "reverse",
                    "missing",
                    "flat",
                    "alt_pairs",
                    "alt_reverse",
                    "alt_missing",
                    "alt_flat",
                    "read_failure",
                    "gross",
                    "strong",
                )
            },
            **{"wide_" + a: b for a, b in motion.items()},
            above=int(hi.sum()),
            normalized_high=int(np.sum(hi & v & ~j)),
            miss_high=int(np.sum(hi & v)),
            miss_wide=int(np.sum(hi & j)),
            active=int(active.sum()),
            frames_bad=int(np.sum(active & error(out.pitch))),
            frames_alt=int(np.sum(active & v)),
            frames_wide=int(np.sum(active & j)),
            high_band_bad=int(np.sum(active & (out.command <= 500.0) & ~v & j)),
            cost=float(np.mean((out.words[:, 5:] - here.words[:, 5:]) ** 2) ** 0.5),
            changed_share=float((h - old[0]).sum() / old[2].sum()),
            delta=[d.catch(out, e) - d.catch(reference, e) for e in x.events] if x else [],
        )
    return dict(pcm=pcm, scores=scores)


def stats(rows, k):
    rec = [u["scores"][k] for u in rows]
    result = dict(n=len(rec))
    for name in rec[0]:
        x = [r[name] for r in rec]
        if name == "delta":
            m = sum(x, [])
            result["drop"] = float(np.mean(m)) if len(m) else None
            result["above3"] = sum(t > 3.0 for t in m)
        else:
            result[name] = sum(x) if isinstance(x[0], int) else float(np.mean(x))
    return result


def summary(rows):
    full = {}
    cry = {}
    for sp in VOICES:
        tab = [r for r in rows if sp == "all" or r["sp"] == sp]
        full[sp] = {k: stats(tab, k) for k in ("baseline", "off")}
        cry[sp] = {k: stats([r for r in tab if r["uid"] in d.CRY], k) for k in ARMS}
    return dict(all_scenes=full, cry=cry)


def show(q):
    for k, r in q["cry"]["all"].items():
        print(
            k, r["missing"], r["frames_bad"], r["frames_wide"], round(r["cost"], 3), r["above3"]
        )


if __name__ == "__main__":
    panel.main(NAME, tag, d.CASES, compare, summary, show)
