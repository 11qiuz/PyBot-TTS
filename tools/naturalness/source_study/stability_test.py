"""W58b. Does a physical noise correction generalize beyond a single octave ambiguity?"""

from __future__ import annotations
import numpy as np
from ..c0_dynamics.public import pcm_hash
from ..register_study import pulse_form as pf, ridges, stats
from ..harmonic_study import flow
from . import study as st, ensemble, repertoire as rep, delivery, ear, stability as sb, wind

NAME = "stability_test"
MAIN = ("cycle_spread", "excess", "strength_spread", "bad", "shape_spread")
PAIRS = (("raw", "moving"), ("right", "moving"), ("right", "reverse"), ("right", "detune"))


def tag(record=False):
    delivery.tag()
    return st.lock(
        NAME,
        (*delivery.MODULES, "octave", "wind", "stability", NAME),
        record,
        (
            *rep.inputs(delivery.IDS, rep.SP),
            st.DOCS / "octave.json",
            st.DOCS / "delivery.json",
            ear.LIB,
        ),
        False,
    )


def compare(sp, uid):
    a, r = rep.material(sp, uid)
    src = flow.voice(a, "moving")
    c = src.control
    hz = float(np.median(c.f0_hz[c.voiced]))
    engine = pf.build(src, "bands")
    layout = wind.prepare(src)
    support = sb.sites(src)
    rows = {k: [] for k in sb.ARMS}
    pcm = {k: [] for k in sb.ARMS}
    amount = {k: [] for k in sb.ARMS}
    for draw in ridges.replace_air(engine, "bands"):
        v = layout.envelope > 0.999
        s = np.linalg.norm(draw.air[v])
        for key, z in sb.versions(draw, layout):
            if (
                z.src is not engine.src
                or not np.array_equal(z.t, engine.t)
                or z.gain is not engine.gain
            ):
                raise ValueError("Pulse change")
            if not np.array_equal(z.air[layout.envelope == 0], draw.air[layout.envelope == 0]):
                raise ValueError("Unvoiced air changed")
            u, y = sb.read(z, support, hz)
            pcm[key].append(pcm_hash(y))
            rows[key].append(u)
            amount[key].append(
                [
                    float(np.linalg.norm(z.air[v] - draw.air[v]) / s),
                    float(20.0 * np.log10(np.linalg.norm(z.air[v]) / s)),
                ]
            )
    if pcm["moving"][0] != r["moving"] or any(len(set(v)) != 3 for v in pcm.values()):
        raise ValueError("Non-reproduction or reused air")
    table = {}
    for k in sb.ARMS:
        x = np.array(amount[k])
        table[k] = dict(
            **sb.summarize(rows[k], rows["moving"]),
            dose=float(x[:, 0].mean()),
            air_db=float(x[:, 1].mean()),
        )
    return dict(pcm=pcm, scores=table)


def summary(rows):
    tests = tuple((a, b, q) for a, b in PAIRS for q in MAIN)
    out = stats.describe(rows, tests)
    totals = {}
    for k in sb.ARMS:
        totals[k] = {
            q: int(round(sum(r["scores"][k]["n"] * r["scores"][k][q] for r in rows)))
            for q in ("missing", "extra", "half", "half_alt", "bad", "bad_alt", "flip")
        }
    n = sum(r["scores"]["moving"]["n"] for r in rows)
    return {**out, "totals": totals, "points": n}


def show(out):
    print(*MAIN)
    for sp, v in out.items():
        for k, d in v["means"].items():
            print(sp, k, *[round(d[q], 5) for q in MAIN])


if __name__ == "__main__":
    ensemble.main(NAME, tag, compare, summary, delivery.CASES, show)
