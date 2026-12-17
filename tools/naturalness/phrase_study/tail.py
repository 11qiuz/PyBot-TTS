"""W64a. Factor-by-factor control of emitted terminal intonation in Welt."""

from __future__ import annotations
import numpy as np
from ..c0_dynamics.corpus import read
from ..harmonic_study import mixture as m, flow, performance as pf
from ..source_study import ear
from . import study as st, lines, probe, panel

NAME = "tail"
MODULES = ("lines", "panel", "probe", NAME)
CASES = tuple(("welt", uid) for uid in lines.TEXTS)
ARMS = ("off", "0111", "1011", "1101", "1110", "0000", "hp", "jitter", "level")
GROUPS = ("tail", "penult", "earlier")


def tag(record=False):
    lines.tag()
    return st.lock(NAME, MODULES, record, (*lines.inputs(voices=("welt",)), ear.LIB))


def compare(sp, uid):
    a = lines.setup(sp, uid)
    base = flow.voice(a, "moving")
    c = base.control
    if not np.allclose(
        m.ratio(m.in_place(a, m.FULL))[c.voiced],
        m.ratio(a.plan)[c.voiced],
        rtol=1e-12,
        atol=1e-14,
    ):
        raise ValueError("Drift in allocation")
    orig = pf.time(base, a.stage.t)
    target = read(lines.INDEX)["cases"][sp][uid]["moving"]
    hz = float(np.median(c.f0_hz[c.voiced]))
    groups = probe.support(a, base)
    pcm, scores, detail = {}, {}, {}
    for k in ARMS:
        src = probe.intervene(a, base, k)
        if k != "level" and not np.allclose(m.power(src), a.want, rtol=1e-7, atol=2e-15):
            raise ValueError("Level drift")
        hashes, obs, values = probe.response(orig, src, a.words, hz)
        if k == "off":
            if hashes[1] != target:
                raise ValueError("W51 not reproduced")
            ref = obs
        pcm[k] = hashes
        values.update(
            spectral=np.sqrt(np.mean((obs.shape - ref.shape) ** 2, axis=-1)),
            change=abs(obs.level - ref.level),
            alt_delta=obs.strength - ref.strength,
        )
        scores[k] = probe.summarize(values, groups)
        detail[k] = [
            dict(
                char=w["hanzi"],
                **probe.summarize(
                    values, {"rime": src.control.voiced & (orig.pos >= b) & (orig.pos < e)}
                )["rime"],
            )
            for w, (_, b, e) in zip(a.words, a.stage.t, strict=True)
        ]
    return dict(pcm=pcm, scores=scores, words=detail)


def summary(rows):
    q = probe.means(rows, ARMS, GROUPS)
    wins = {}
    for k in ARMS:
        wins[k] = {}
        for g in GROUPS:
            pairs = [
                (r["scores"][k][g], r["scores"]["off"][g])
                for r in rows
                if r["scores"][k][g]["frames"]
            ]
            wins[k][g] = {
                v: sum(x[v] > y[v] for x, y in pairs) for v in ("hit", "alt_hit", "margin")
            }
    return dict(groups=q, wins=wins)


def show(q):
    for k, u in q["groups"].items():
        print(
            k,
            *[round(u["tail"][m], 3) for m in ("hit", "alt_hit", "margin", "hnr", "spectral")],
            q["wins"][k]["tail"],
        )


if __name__ == "__main__":
    panel.main(NAME, tag, CASES, compare, summary, show)
