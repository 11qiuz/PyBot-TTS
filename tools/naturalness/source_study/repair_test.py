"""W53b. Which analytic correction survives the nonstationary renderer?"""

from __future__ import annotations
import argparse
from math import comb
import numpy as np
from ..c0_dynamics.control import HOP
from ..c0_dynamics.public import pcm_hash
from ..c0_dynamics.excitation import prepare
from ..c0_dynamics.corpus import read
from ..register_study import (
    alignment,
    open_controls,
    corpus,
    pulse_form,
    stats,
    inspection,
    oracle,
    meter,
)
from ..harmonic_study import checks, calibration as cal
from . import study as st, repair as rp

NAME = "repair_test"
MAIN = ("first", "pair", "fine", "color", "band")
ARMS = (*rp.ARMS, *rp.AUX, "fixed", "relative")
PAIRS = (
    ("111", "mean"),
    ("111", "backward"),
    ("111", "pair"),
    ("111", "fixed"),
    ("111", "relative"),
)


def tag(record=False):
    return st.lock(
        NAME, ("repair", "peaks", "repair_test"), record, (cal.FILE, st.DOCS / "audit.json")
    )


def measurements(y, t, f):
    spec = meter.spectrum(y, t)
    h = meter.harmonics(spec, f, n=rp.N)
    mid = meter.db(meter.power(spec, 350.0, 2700.0))
    return h[:, 0] - mid, h[:, 0] - h[:, 1], h - h.mean(1, keepdims=True)


def compare(r):
    from ..harmonic_study import pitch_transfer

    ctl = open_controls.load(r)
    src = prepare(ctl, r["seed"])
    t, f = alignment.select(src.control)
    n = len(src.control.voiced)
    mic = corpus.reference(r)
    z = measurements(mic, t - HOP // 2, f)
    target = inspection.broad(mic)
    lev, ref = oracle.analysis(mic, n, True)
    active = lev > -32.0
    edits = rp.plan(ctl, src)
    scores, pcm = {}, {}
    for key in ARMS:
        if key in ("fixed", "relative"):
            x = pitch_transfer.adjusted(src, "fix" if key == "fixed" else "relative")
        else:
            x = rp.apply(src, edits.index, edits.request(key), edits.want)
        y = pulse_form.render(pulse_form.build(x, "base"))
        pcm[key] = [pcm_hash(y)]
        actual = inspection.broad(y)
        d = measurements(y, t, f)
        e, sp = oracle.analysis(y, n)
        h = d[0] - z[0]
        balance = d[1] - z[1]
        spec = d[2] - z[2]
        scores[key] = dict(
            first=float(np.mean(abs(h))),
            first_bias=float(np.mean(h)),
            pair=float(np.mean(abs(balance))),
            pair_bias=float(np.mean(balance)),
            fine=checks.rmse(spec),
            middle=checks.rmse(spec[:, 2:]),
            color=checks.rmse((sp - ref)[active]),
            level=checks.rmse((e - lev)[active]),
            band=abs(actual["whole_low"] - target["whole_low"]),
            bass=abs(actual["entire"] - target["entire"]),
        )
    old = read(st.hs.DOCS / "pitch_transfer.json")["pcm"][r["uid"]]
    if any(
        pcm[k] != old[q] for k, q in (("000", "base"), ("fixed", "fix"), ("relative", "relative"))
    ):
        raise ValueError("Historical baseline changed")
    return dict(pcm=pcm, scores=scores, limit=float(np.mean(abs(edits.blocks.sum(0)) > 9.0)))


def summary(rows):
    tests = tuple((a, b, k) for a, b in PAIRS for k in MAIN)
    count = len(tests) + 4 * len(MAIN)
    out = stats.describe(rows, ())
    effects = {}
    for k in rows[0]["scores"]["000"]:
        x = {a: np.array([r["scores"][a][k] for r in rows]) for a in ARMS}
        terms = {}
        for i, fac in enumerate(rp.FACTORS):
            terms[fac] = sum(
                (x[a[:i] + "1" + a[i + 1 :]] - x[a]) / (3 * comb(2, a.count("1")))
                for a in rp.ARMS
                if a[i] == "0"
            )
        total = x["111"] - x["000"]
        if not np.allclose(sum(terms.values()), total):
            raise ValueError("Inconsistent marginal effects")
        terms["all"] = total
        for a, b in (*PAIRS, ("111", "001"), ("111", "inverted")):
            terms[a + "-" + b] = x[a] - x[b]
        effects[k] = {
            q: st.paired(
                rows, v, count if k in MAIN and q not in ("111-001", "111-inverted") else 1
            )
            for q, v in terms.items()
        }
    return {
        **out,
        "effects": effects,
        "main": MAIN,
        "clipped": float(np.mean([r["limit"] for r in rows])),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("record", "verify", "run", "report"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    t = tag(a.task == "record")
    print(t, flush=True)
    if a.task in ("run", "report"):
        out = st.run(NAME, t, compare, summary, a.workers, a.task == "report")
        print(*MAIN)
        for key, grp in out.items():
            for m in ("000", "111", "fixed", "relative"):
                print(key, m, *[round(grp["means"][m][k], 4) for k in MAIN])
