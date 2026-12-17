"""W77a. Timing vs vowel and utterance spectral centering."""

from __future__ import annotations
import numpy as np
from ..articulation_study import axis, meter, bend
from ..c0_dynamics.corpus import read
from ..c0_dynamics.public import pcm_hash
from ..harmonic_study import examples as ex
from . import study as st, spread, regions, panel, travel, meters

NAME = "travel_test"
INDEX = st.DOCS / (NAME + ".json")
DEPS = (*regions.DEPS, "travel", NAME)
OPTIONS = {
    "local": dict(origin="local"),
    "local_ahead": dict(origin="local", travel=0.45),
    "phrase": {},
    "ahead": dict(travel=0.45),
    "delayed": dict(travel=-0.45),
    "clock": dict(origin="clock", travel=0.45),
    "open": dict(origin="zero", travel=0.45),
    "negative": dict(travel=0.45, direction=-1),
    "low": dict(travel=0.45, region="low"),
    "high": dict(travel=0.45, region="high"),
}
ARMS = ("moving", "follow", *OPTIONS)
IE = ("ie_path", "ie_middle", "ie_motion", "ie_late", "ie_pole", "middle", "ie_increase")
IAN = ("motion", "arc", "path", "pole")
SMALL = ("tint", "drift", "correlation", "power_db", "ms", "peak_db")


def tag(record=False):
    if regions.tag() != read(regions.INDEX)["version"]:
        raise ValueError("Stage changed")
    return st.lock(
        NAME,
        DEPS,
        record,
        (
            regions.INDEX,
            spread.INDEX,
            spread.vowel.INDEX,
            axis.trace.validation.INDEX,
            axis.invariance.INDEX,
        ),
    )


def actions(t, delta, k):
    yield "moving", t, dict(ms=0.0, peak=0.0)
    value, _ = bend.shape(t, [k], delta, "follow")
    yield "follow", bend.apply(t, value), dict(ms=0.0, peak=float(np.max(abs(value)) / bend.DB))
    p = travel.prepare(t, delta[1])
    for name, opt in OPTIONS.items():
        value, report = travel.field(t, p, [k], **opt)
        if len(report) != 1:
            raise ValueError("Gesture omitted")
        yield name, bend.apply(t, value), report[0]


def rms(q):
    return np.sqrt(np.mean(q**2))


def inspect(y, t, k, base):
    a, b = t.spans[k][1:]
    z = t.src.control
    v = np.flatnonzero(z.voiced[a:b]) + a
    x = np.asarray(meter.observe(y, t.spans[k])["bands"])
    e = rms(y[int(a) * meter.HOP : int(b) * meter.HOP].astype(float))
    if base is None:
        base = x, e
    d = x - base[0]
    q = {**spread.inspect(y, z, t.spans[k]), **axis.measure(y, t.spans[k])}
    q.update(
        tint=float(rms(d.mean(0))),
        drift=float(rms(d)),
        correlation=float(meters.repeat(y, v, z.f0_hz[v]).mean()),
        power_db=float(20 * np.log10(e / base[1])),
    )
    return q, base


def check(t, new, k):
    s = t.src
    r = new.src
    if (
        s.control is not r.control
        or t.spans is not new.spans
        or t.pos is not new.pos
        or r.seed != s.seed
    ):
        raise ValueError("Control change")
    a, b = t.spans[k, 1:]
    keep = np.ones(len(s.control.voiced), bool)
    keep[a:b] = ~s.control.voiced[a:b]
    for key in ("magnitude_h", "magnitude_n"):
        if not np.array_equal(getattr(s, key)[keep], getattr(r, key)[keep]):
            raise ValueError("Nonlocal gain")


def test(sp, u):
    z, r = spread.take(sp, u)
    v = z.current
    t = v.item
    k = r["index"]
    skip = bool(r.get("overlap") or r["expected"] != r["actual"] or r["tone"] != 1)
    if skip:
        return dict(skip=True, pcm={}, rows={})
    pcm, rows = {}, {}
    base = None
    for name, new, detail in actions(t, v.motion, k):
        check(t, new, k)
        y = ex.render(new.src)
        pcm[name] = pcm_hash(y)
        data, base = inspect(y, new, k, base)
        rows[name] = dict(**data, ms=detail["ms"], peak_db=detail["peak"])
    if pcm["moving"] != r["pcm"]:
        raise ValueError("Earlier reading changed")
    return dict(skip=False, pcm=pcm, rows=rows)


def differences(d, keys, left, right, names, arms=ARMS):
    x = []
    valid = []
    for j in keys:
        a, b = d[spread.code(j, left)], d[spread.code(j, right)]
        if a["skip"] or b["skip"]:
            continue
        valid.append(j)
        x.append([[a["rows"][arm][k] - b["rows"][arm][k] for k in names] for arm in arms])
    x = np.asarray(x)
    return dict(
        carriers=valid,
        arms={
            arm: dict(
                mean=dict(zip(names, x[:, i].mean(0).tolist())),
                win=dict(zip(names, (x[:, i] > 0).sum(0).tolist())),
                better=dict(zip(names, (x[:, i] > x[:, 0]).sum(0).tolist())),
                scores=x[:, i].tolist(),
            )
            for i, arm in enumerate(arms)
        },
    )


def residuals(rows, arms=ARMS, fields=SMALL):
    x = np.array(
        [[[r["rows"][a][k] for k in fields] for a in arms] for r in rows if not r["skip"]]
    )
    return {
        a: dict(
            mean=dict(zip(fields, x[:, i].mean(0).tolist())),
            max_abs=dict(zip(fields, np.abs(x[:, i]).max(0).tolist())),
        )
        for i, a in enumerate(arms)
    }


def summary(rows):
    groups = {}
    aux = {}
    for sp in st.SP:
        d = {r["uid"]: r for r in rows if r["sp"] == sp}
        groups[sp] = {
            name: {
                letter: dict(
                    ie=differences(d, keys, 2 * i + 1, 4 + i, IE),
                    ian=differences(d, keys, 2 * i, 2 * i + 1, IAN),
                )
                for i, letter in enumerate(("t", "d"))
            }
            for name, keys in spread.CARRIERS.items()
        }
        aux[sp] = residuals(
            [v for u, v in d.items() if u.startswith("t_") and not u.startswith("t_0_")]
        )
    tests = {}
    for letter, q in groups["welt"]["other"].items():
        keys = {}
        for pair, k in (("ie", "ie_path"), ("ian", "motion"), ("ian", "arc")):
            p = q[pair]["arms"]
            a = p["ahead"]

            def better(v):
                return bool(a["mean"][k] > p[v]["mean"][k])

            keys[k] = dict(
                positive=better("moving") and a["better"][k] >= 4,
                over_prior=better("follow"),
                over_sign=better("negative"),
                over_local=better("local_ahead"),
                over_delay=better("delayed"),
                over_sync=better("phrase"),
            )
        tests[letter] = keys
    return dict(groups=groups, tests=tests, aux=aux)


def show(q):
    for letter, d in q["groups"]["welt"]["other"].items():
        print(letter)
        for pair, k in (("ie", "ie_path"), ("ian", "motion"), ("ian", "arc")):
            print(k, np.round([a["mean"][k] for a in d[pair]["arms"].values()], 2))


if __name__ == "__main__":
    panel.main(NAME, tag, spread.CASES, test, summary, show)
