"""W82b. Separate local real correlation, quadrature projection and energy budget."""

from __future__ import annotations
from dataclasses import replace
from functools import lru_cache
import numpy as np
from ..c0_dynamics.control import HOP
from ..c0_dynamics.corpus import read, fingerprint
from ..c0_dynamics.public import pcm_hash
from ..register_study import pulse_form as pulse
from ..segment_study import material as ma, frozen, vowel, meters
from ..articulation_study import axis
from . import study as st, pressure, randomness as rand, panel, turbulence as wind

NAME = "condition"
INDEX = st.DOCS / (NAME + ".json")
DEPS = (*rand.DEPS, "turbulence", NAME)
CASES = tuple(("welt", f"t_{j}_{i}") for j in (0, 1, 5, 7) for i in range(4))
ARMS = {
    "base": None,
    "orth": wind.Setting("real"),
    "sham": wind.Setting("imag"),
    "power": wind.Setting("none", "bands"),
    "joint": wind.Setting("real", "bands"),
    "detail": wind.Setting("none", "detail"),
    "both": wind.Setting("real", "detail"),
}
FIELDS = (
    "hit",
    "corr",
    "balance",
    "interference",
    "air_lag",
    "level",
    "change",
    "motion",
    "arc",
    "ie_path",
    "period",
    "air",
    "cross",
    "limiting",
    "error_db",
)


def tag(record=False):
    if rand.tag() != read(rand.INDEX)["version"]:
        raise ValueError("Changed source experiment")
    return st.lock(
        NAME,
        DEPS,
        record,
        (
            rand.INDEX,
            ma.INDEX,
            frozen.INDEX,
            rand.ear.LIB,
            vowel.INDEX,
            axis.invariance.INDEX,
            axis.trace.validation.INDEX,
        ),
    )


@lru_cache(maxsize=1)
def sources():
    return read(rand.INDEX)["cases"]


def origin(s, u):
    key = st.key(s, u)
    p = st.CACHE / rand.NAME / (key + ".json")
    if sources()[key] != fingerprint(p):
        raise ValueError("Source receipt")
    return read(p)


def sample(t, k, hz, y, h, n, n0, baseline):
    _, a, b = t.spans[k]
    q = pressure.sample(t.src, t.spans[k], hz, y, h, n)
    q.update(axis.measure(y, t.spans[k]))
    q["ie_path"] = vowel.measure(y, t.spans[k])["ie_path"]
    ix = np.repeat(t.src.control.voiced[a:b], HOP)
    g, g0 = n[a * HOP : b * HOP][ix], n0[a * HOP : b * HOP][ix]
    old = np.mean(g0 * g0)
    db = float(meters.db(np.mean(g * g) / old))
    level = float(meters.db(np.mean(y[a * HOP : b * HOP] ** 2)))
    q.update(
        level=level,
        change=db,
        period=q["hh"],
        air=q["nn"],
        cross=q["hn"],
        limiting=float(np.sqrt(np.mean((g - g0) ** 2) / old)),
        error_db=abs(db),
    )
    if baseline is not None:
        q["level"] = abs(q["level"] - baseline)
    return [float(q[a]) for a in FIELDS], level


def test(s, u):
    src = origin(s, u)
    z = ma.load(s, u)
    k = ma.CASES[u]["index"]
    data = {}
    checks = {}
    for key, t in rand.stages(z, s, k):
        if key == "plain":
            continue
        vals = []
        hashes = []
        for j, offset in enumerate(rand.OFFSETS):
            engine = pulse.build(replace(t.src, seed=t.src.seed + offset), "bands")
            h = pressure.components(engine)
            row = []
            baseline = None
            for arm, action in ARMS.items():
                n = wind.shape(t.src, h, engine.air, action)
                y = pulse.iv.finish(t.src, h, n)
                obs, lev = sample(t, k, float(z.data["center"]), y, h, n, engine.air, baseline)
                hashes.append(pcm_hash(y))
                if arm == "base":
                    baseline = lev
                    obs[FIELDS.index("level")] = 0.0
                    if hashes[-1] != src["pcm"][key][j * (len(rand.OFFSETS) + 1)]:
                        raise ValueError("Changed diagonal")
                row.append(obs)
            vals.append(row)
        data[key] = vals
        checks[key] = hashes
    return dict(pcm=checks, items=data)


def describe(x):
    # Rows, seeds, arms, measurements.
    out = {}
    for j, a in enumerate(ARMS):
        out[a] = {}
        for i, f in enumerate(FIELDS):
            table = x[:, :, j, i]
            base = x[:, :, 0, i]
            change = table - base
            out[a][f] = dict(
                mean=float(table.mean()),
                sd=float(np.sqrt(np.mean(table.var(1)))),
                p95=float(np.percentile(table, 95)),
                delta=float(change.mean()),
                smaller=int(np.sum(table.std(1) < base.std(1))),
            )
    return out


def summary(rows):
    groups = {}
    for tag, subset in [("cards", rows[:4]), ("other", rows[4:])]:
        for stage in ("moving", "read"):
            groups[tag + "_" + stage] = describe(np.array([r["items"][stage] for r in subset]))
    return dict(fields=FIELDS, offsets=rand.OFFSETS, arms=list(ARMS), groups=groups)


def show(q):
    for key in ("other_moving", "other_read"):
        print(key)
        for a, d in q["groups"][key].items():
            print(
                a,
                [round(d[w]["sd"], 4) for w in ("corr", "hit")],
                [round(d[w]["mean"], 3) for w in ("hit", "interference", "air_lag", "error_db")],
            )


if __name__ == "__main__":
    panel.main(NAME, tag, CASES, test, summary, show)
