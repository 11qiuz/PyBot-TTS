"""W71b. Dissect the timbre map, with all other fields held at the aligned voice."""

from __future__ import annotations
from functools import lru_cache
import numpy as np
from ..c0_dynamics.control import split, validate
from ..c0_dynamics.public import pcm_hash
from ..c0_dynamics.corpus import read
from ..harmonic_study import examples as ex
from . import study as st, arc, invariance, capture, clocks, panel, mapping, trace, meter, factor

NAME = "axis"
INDEX = st.DOCS / (NAME + ".json")
DEPS = (*capture.DEPS, "arc", "invariance", "factor", NAME)
MODES = (*trace.MODES, *invariance.TOOLS)
ARMS = ("neutral", "plain", "bent", "tint", "linear", "align", "pre", "later")


@lru_cache(maxsize=1)
def instruments():
    return read(invariance.INDEX)


def tag(record=False):
    if (
        read(factor.INDEX)["version"] != factor.tag()
        or instruments()["version"] != invariance.tag()
    ):
        raise ValueError("Instrument mismatch")
    return st.lock(
        NAME, DEPS, record, (*mapping.inputs(), invariance.INDEX, factor.INDEX, capture.INDEX)
    )


def measure(y, span):
    q = meter.score(meter.observe(y, span), trace.data()["models"])
    d = {k: q[k] for k in trace.MODES}
    z = arc.measure(y, span)
    for k, op in invariance.TOOLS.items():
        d[k] = float(meter.apply(op(z), instruments()["results"][k]["model"]))
    return d


def center(c):
    return float(np.exp2(np.median(np.log2(c.f0_hz[c.voiced]))))


def warp(c, hz):
    from pybot_cyber_larynx import _alignment as align

    axis = align._axis(hz)
    v = c.voiced
    w = align.smooth(v.astype(float), 1.1)[:, None]
    return w * align.warp(c.log_env, axis) + (1.0 - w) * align.warp(
        c.log_env, 0.52 * axis + 0.48 * align.FREQ
    )


def views(c):
    a, b = c["native"], c["aligned"]
    v = b.voiced
    level, actual = split(b.log_env[v])
    other = warp(a, center(b))
    yield "neutral", a
    for key, field, match in (
        ("plain", a.log_env, False),
        ("bent", other, False),
        ("tint", other, True),
        ("linear", a.log_env, True),
    ):
        z = b.copy()
        x = split(field[v])[1]
        if match:
            x += actual.mean(axis=0) - x.mean(axis=0)
        z.log_env[v] = split(x)[1] + level[:, None]
        if not np.allclose(split(z.log_env[v])[0], level, rtol=0, atol=1.0e-9):
            raise ValueError("Energy changed")
        yield key, validate(z)
    yield "align", b
    yield "pre", c["pre"]


def test(sp, uid):
    ref = mapping.prior()["pcm"][st.key(sp, uid)]
    if not ref:
        return dict(pcm={}, items=[])
    c, d = capture.load(sp, uid)
    pcm = {}
    items = [
        dict(name=w["hanzi"], index=i, rime=w["rime"], scores={})
        for i, w in enumerate(mapping.measurements(sp, uid))
        if w["rime"] in ("ian", "ie")
    ]
    for arm, z in views(c):
        y = capture.wave(z, d["seed"])
        pcm[arm] = pcm_hash(y)
        label = {"neutral": "native", "align": "aligned", "pre": "pre"}.get(arm)
        if label and pcm[arm] != ref[label]:
            raise ValueError("Changed endpoint")
        for w in items:
            w["scores"][arm] = measure(y, d["grid"][w["index"]])
    _, t = mapping.generate(sp, uid, False)
    y = ex.render(t.src)
    pcm["later"] = pcm_hash(y)
    if pcm["later"] != ref["moving"]:
        raise ValueError("W51 reproduction")
    for w in items:
        w["scores"]["later"] = measure(y, t.spans[w["index"]])
    return dict(pcm=pcm, items=items, hz=center(c["aligned"]))


def metrics(rows):
    v = np.array([q["rime"] == "ian" for q in rows])
    if not v.any() or v.all():
        raise ValueError("No contrast")
    out = {}
    for k in MODES:
        x = np.array([q[k] for q in rows])
        out[k] = dict(
            auc=trace.auc(x[v], x[~v]),
            gap=float(x[v].mean() - x[~v].mean()),
            means=[float(x[v].mean()), float(x[~v].mean())],
        )
    return out


def summary(rows):
    out = {}
    for s in st.SP:
        z = [w for t in rows if t["sp"] == s and t["uid"] != clocks.ORIG for w in t["items"]]
        out[s] = {a: metrics([dict(rime=w["rime"], **w["scores"][a]) for w in z]) for a in ARMS}
    return dict(groups=out, arc_passed=instruments()["passed"] and instruments()["null"])


def show(q):
    for k, v in q["groups"].items():
        print(
            k, [(m, round(v[m]["motion"]["gap"], 3), round(v[m]["arc"]["gap"], 3)) for m in ARMS]
        )


if __name__ == "__main__":
    panel.main(NAME, tag, clocks.CASES, test, summary, show)
