"""W64b. Can terminal pitch be carried without a net gain of periodic power?"""

from __future__ import annotations
import numpy as np
from ..c0_dynamics.corpus import read
from ..harmonic_study import flow, performance as pf
from ..source_study import ear
from . import study as st, lines, tail, probe, carry, panel

NAME = "schedule"
MODULES = (*tail.MODULES, "carry", NAME)
CASES = tuple((sp, u) for sp in st.SP for u in lines.TEXTS)
ARMS = ("off", *carry.MODES)
GROUPS = (*tail.GROUPS, "begin", "middle", "release")
TARGET = st.DOCS / "tail.json"


def tag(record=False):
    tail.tag()
    return st.lock(NAME, MODULES, record, (*lines.inputs(), TARGET, ear.LIB))


def region(a, base):
    groups = probe.support(a, base)
    pos = np.full(len(base.control.voiced), -1.0)
    for _, b, e in a.stage.t:
        ix = np.flatnonzero(base.control.voiced[b:e]) + b
        pos[ix] = (np.arange(len(ix)) + 0.5) / max(1, len(ix))
    t = groups["tail"]
    return dict(
        **groups,
        begin=t & (pos <= 0.25),
        middle=t & (pos > 0.25) & (pos < 0.75),
        release=t & (pos >= 0.75),
    )


def compare(sp, uid):
    a = lines.setup(sp, uid)
    b = flow.voice(a, "moving")
    c = b.control
    hz = float(np.median(c.f0_hz[c.voiced]))
    orig = pf.time(b, a.stage.t)
    target = read(lines.INDEX)["cases"][sp][uid]["moving"]
    groups = region(a, b)
    pcm, scores = {}, {}
    ref = loan = None
    for k in ARMS:
        if k == "off":
            q = b
        else:
            q, z = carry.route(b, a.stage.t, a.words, k)
            if loan is None:
                loan = z
            if z.groups != loan.groups or not np.array_equal(z.cost, loan.cost):
                raise ValueError("Unequal budget")
            if k in carry.BALANCED:
                h0, n0, w0 = probe.shares(b)
                h, n, w = probe.shares(q)
                for i, j, *_ in loan.groups:
                    for x, y in ((h, h0), (n, n0)):
                        if not np.isclose(np.sum(x[i:j]), np.sum(y[i:j]), rtol=1e-9, atol=1e-14):
                            raise ValueError("Clause balance")
        pcm[k], obs, values = probe.response(orig, q, a.words, hz)
        if k == "off":
            ref = obs
            if target != pcm[k][1] or (
                sp == "welt" and pcm[k] != read(TARGET)["pcm"][st.key(sp, uid)]["off"]
            ):
                raise ValueError("Changed starting point")
        values.update(
            spectral=np.sqrt(np.mean((obs.shape - ref.shape) ** 2, axis=-1)),
            change=abs(obs.level - ref.level),
            alt_delta=obs.strength - ref.strength,
        )
        scores[k] = probe.summarize(values, groups)
    return dict(pcm=pcm, scores=scores, balances=loan.groups)


def differences(rows, first, second, key, field):
    d = np.array(
        [
            r["scores"][first][key][field] - r["scores"][second][key][field]
            for r in rows
            if r["scores"][first][key]["frames"]
        ]
    )
    return dict(
        positive=int(np.sum(d > 1e-10)),
        negative=int(np.sum(d < -1e-10)),
        total=len(d),
        mean=float(d.mean()),
    )


def summary(rows):
    q = {}
    for sp in st.SP:
        subset = [r for r in rows if r["sp"] == sp]
        budgets = [x for r in subset for x in r["balances"]]
        ratio = sum(x[-1] for x in budgets) / max(1.0e-16, sum(x[3] for x in budgets))
        tests = {}
        for second in ("off", "even", "edge", "free", "matched"):
            tests[second] = {
                k: {
                    m: differences(subset, "carry", second, k, m)
                    for m in ("hit", "alt_hit", "margin", "alt_delta", "spectral")
                }
                for k in GROUPS
            }
        q[sp] = dict(
            groups=probe.means(subset, ARMS, GROUPS),
            tests=tests,
            clauses=len(budgets),
            limited=sum(x[3] > x[4] for x in budgets),
            no_dose=sum(x[-1] <= 1e-20 for x in budgets),
            coverage=float(ratio),
        )
    return dict(voices=q)


def show(q):
    for sp, r in q["voices"].items():
        print(sp, r["coverage"])
        for k, u in r["groups"].items():
            print(
                k,
                *[round(u["tail"][m], 3) for m in ("hit", "alt_hit", "margin", "spectral")],
                round(u["earlier"]["hit"], 3),
            )


if __name__ == "__main__":
    panel.main(NAME, tag, CASES, compare, summary, show)
