"""W31d. Locate an interband lag before and after the two R5.2 text plans interact."""

from __future__ import annotations
import argparse
from itertools import product
from math import factorial
import numpy as np
from ..c0_dynamics.control import HOP, stream, clean, split, compose
from ..c0_dynamics.public import pcm_hash, FIELDS
from ..c0_dynamics.corpus import read
from ..c0_dynamics.render import speech
from . import (
    interband as ib,
    advance_test,
    advance,
    corpus,
    lingual,
    open_controls,
    trace_cache,
    tracer,
    body,
    stats,
    accents,
    inflection,
    budget_test,
    spoken_test,
)
from .freeze import lock

NAME = "upstream"
ROOT = corpus.CACHE / NAME
SLOTS = ("v", "unvoiced", "power", "phonation")
CODES = tuple("".join(p) for p in product("01", repeat=4))
METRICS = ("sweep", "rate", "timing", "rel", "low", "cross", "other_sweep", "other_timing")
STEPS = (
    ("raw105", "c105"),
    ("raw105", "mic"),
    ("0000", "raw105"),
    ("1111", "0000"),
    ("connected105", "1111"),
    ("released105", "connected105"),
    ("flow105", "released105"),
    ("calibrated105", "flow105"),
    ("base105", "calibrated105"),
    ("base", "base105"),
    ("base105", "c105"),
    ("warped", "base"),
    ("w3", "warped"),
    ("plan", "w3"),
    ("early", "plan"),
)
PRIMARY = tuple((a, b, k) for a, b in STEPS for k in ("rate", "sweep", "timing"))
EXTRA = tuple(
    (a, b, k)
    for a, b in [
        *STEPS,
        ("c105", "mic"),
        ("c0", "mic"),
        ("raw", "mic"),
        ("aligned", "0000"),
        ("base", "mic"),
        ("plan", "mic"),
        ("early", "mic"),
    ]
    for k in (
        *METRICS,
        "duration",
        "path",
        "chord",
        "err_multi",
        "err_wide",
        "err_rate",
        "err_timing",
        "err_sweep",
        "err_cross",
    )
    if (a, b, k) not in PRIMARY
)


def pool():
    return corpus.rows("enroll", "welt") + corpus.rows("probe", "welt")


def verify(record=False):
    z = pool()
    return lock(
        NAME,
        {"a": advance_test.verify()},
        ("upstream",),
        record=record,
        observed=ROOT.exists(),
        extras=tuple(lingual.path(r) for r in z) + tuple(trace_cache.path(r) for r in z),
    )


def fixed(c):
    x = c.copy()
    x.f0_hz[x.voiced] = 105.0
    return x


def mixes(a, b):
    if not np.array_equal(a.voiced, b.voiced):
        raise ValueError("Unexpected gate change")
    if any(
        not np.array_equal(getattr(a, k), getattr(b, k))
        for k in FIELDS
        if k not in ("bap", "rd", "f0_hz", "log_env")
    ):
        raise ValueError("Unaccounted change")
    ea, sa = split(a.log_env)
    eb, sb = split(b.log_env)
    for code in CODES:
        if code in ("0000", "1111"):
            yield code, fixed(a if code == "0000" else b)
            continue
        q = fixed(a)
        v, u, e, p = [x == "1" for x in code]
        z = np.where(np.where(a.voiced, v, u)[:, None], sb, sa)
        q.log_env = compose(eb if e else ea, z)
        if p:
            q.bap = b.bap.copy()
            q.rd = b.rd.copy()
        yield code, q


def augment(c):
    if c.n_samples is None:
        c.n_samples = len(c.voiced) * HOP
    return c


def stages(r, c, w, b, t):
    from pybot_cyber_larynx import _connected as layer
    from pybot_cyber_larynx.mandarin._voice import map_spans, calibrate, balance

    u = lingual.frozen().plan(r["text"])
    if w != lingual.summary(u) or not np.array_equal(t.reading.spans, u.spans):
        raise ValueError("Planner changed")
    span = np.array(u.spans, int)
    s = t.seed
    yield "raw", augment(u.control.copy()), span
    yield "raw105", fixed(augment(u.control.copy())), span
    a = augment(layer.neutral_reading(u))
    for code, z in mixes(a, t.aligned.control):
        yield code, z, span
    yield "aligned", t.aligned.control.copy(), span
    x = tracer.connect(t)
    yield "connected105", fixed(x), span
    d = (1.0 + 0.78 * (t.aligned.duration - 1.0)) * (1.0 + 0.27 * (t.steps - 1.0))
    dt = layer.release(x, t.reading, d, t.hz, t.rate, t.ref.breath, t.ref.pitch_range, t.seed)
    yield "released105", fixed(x), span
    x = augment(layer.reflow(x, layer.suffix_timing(t.reading, dt)))
    q = map_spans(t.reading.spans, t.reading.control.voiced, x.voiced)
    if not np.array_equal(q, b):
        raise ValueError("Timing disagreement")
    yield "flow105", fixed(x), b
    calibrate(x, speech(x, s), t.ref)
    v = x.voiced
    x.rd[v] = np.clip(x.rd[v], 0.61, 1.76)
    yield "calibrated105", fixed(x), b
    balance(x, t.reading.units, q)
    if (
        any(not np.array_equal(getattr(x, k), getattr(c, k)) for k in FIELDS)
        or x.n_samples != c.n_samples
    ):
        raise ValueError("Failed to reconstruct text control")
    yield "base105", fixed(x), b
    yield "base", x, b


def measure(r, tag):
    w, b = lingual.load(r)
    t = trace_cache.load(r)
    c = corpus.load(r, True)
    u = body.control(c, "welt")
    v = open_controls.load(r)
    m = lingual.project(b, c)
    h = accents.align(v, u, m, "bands")[0]
    y = corpus.reference(r)
    goals = [ib.line(w, y, len(v.voiced), h, True, bool(j)) for j in (0, 1)]
    scores = {}
    hashes = {}

    def add(k, x, control, span, real=False):
        scores[k] = {}
        if not real:
            hashes[k] = pcm_hash(x)
        for j, ref in enumerate(goals):
            z = ref if real else ib.line(w, x, len(control.voiced), span, False, bool(j))
            prefix = "other_" if j else ""
            scores[k].update({prefix + a: b for a, b in ib.scores(ref, z).items()})

    add("mic", y, v, h, True)
    add("c0", speech(v, t.seed), v, h)
    add("c105", speech(fixed(v), t.seed), v, h)
    for k, x, span in stages(r, c, w, b, t):
        add(k, speech(x, t.seed), x, span)
    add("warped", speech(u, t.seed), u, m)
    add("w3", body.infer(c, t.seed, "welt"), u, m)
    a = inflection.initialize(c, t.seed, w, b)
    src = inflection.adjusted(a, w, inflection.TRIALS["base"])
    for key, g in (("plan", src), ("early", advance.apply(src, w, a.t))):
        add(key, budget_test.render(g, "bands"), a.anchor, a.t)
    if hashes["base"] != pcm_hash(speech(c, t.seed)):
        raise ValueError("Different R5.2 result")
    if r["part"] == "probe":
        old = read(corpus.DOCS / "advance_test.json")["pcm"][r["uid"]]
        if hashes["plan"] != old["base"] or hashes["early"] != old["early"]:
            raise ValueError("Calibration drift")
    clean()
    return dict(
        version=tag,
        sp=r["sp"],
        part=r["part"],
        uid=r["uid"],
        source=r["source"],
        scores=scores,
        hashes=hashes,
    )


def attribute(scores):
    rows = {"none": {k: 0.0 for k in METRICS}}
    for j, name in enumerate(SLOTS):
        row = rows[name] = {k: 0.0 for k in METRICS}
        for code in CODES:
            if code[j] == "1":
                continue
            n = code.count("1")
            weight = factorial(n) * factorial(3 - n) / 24.0
            other = code[:j] + "1" + code[j + 1 :]
            for k in METRICS:
                row[k] += weight * (scores[other][k] - scores[code][k])
    for k in METRICS:
        if not np.isclose(sum(x[k] for x in rows.values()), scores["1111"][k] - scores["0000"][k]):
            raise ValueError("Nonadditive attribution")
    return rows


def run(tag, workers, report):
    records = []
    for x in stream(spoken_test.one, [(r, tag, report, ROOT, measure) for r in pool()], workers):
        records.append(x)
        print(x["uid"], flush=True)
    a = stats.describe(records, PRIMARY, EXTRA)
    stats.export(
        NAME, records, dict(version=tag, pcm={x["uid"]: x["hashes"] for x in records}, **a)
    )
    changes = [{**r, "scores": attribute(r["scores"])} for r in records]
    key = tuple((s, "none", m) for s in SLOTS for m in ("timing", "rate", "sweep", "rel"))
    ex = tuple((s, "none", m) for s in SLOTS for m in METRICS if (s, "none", m) not in key)
    b = stats.describe(changes, key, ex)
    stats.export(NAME + "_effects", changes, dict(version=tag, **b))
    for z in (a, b):
        for k, v in z["means"].items():
            print(k, *[round(v[m], 4) for m in METRICS[:4]])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("record", "verify", "run", "report"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    tag = verify(a.task == "record")
    print(tag, flush=True)
    if a.task in ("run", "report"):
        run(tag, a.workers, a.task == "report")
