"""W75a. At fixed identity and duration, separate fade level and periodic support."""

from __future__ import annotations

import numpy as np
from ..c0_dynamics.public import pcm_hash
from ..c0_dynamics.corpus import read
from ..harmonic_study import examples as ex, mixture
from . import study as st, panel, material as ma, sequence as seq, stages, meters, sustain

NAME = "support"
INDEX = st.DOCS / (NAME + ".json")
DEPS = (*seq.DEPS, NAME, "sustain")
ARMS = {
    "base": dict(level=0.0, air=0.0),
    "gain": dict(air=0.0),
    "core": dict(level=0.0),
    "both": {},
    "late": dict(window="late"),
    "full": dict(level=1.0, air=1.0, window="all"),
}
FIELDS = (
    "rime_db",
    "ratio",
    "accurate",
    "correlation",
    "end_correlation",
    "active_ms",
    "motion",
    "arc",
    "last_hnr",
    "last_power",
)


def tag(record=False):
    if seq.tag() != read(seq.INDEX)["version"]:
        raise ValueError("Changed trajectory")
    return st.lock(
        NAME,
        DEPS,
        record,
        (
            ma.INDEX,
            seq.INDEX,
            seq.account.ear.LIB,
            seq.account.invariance.INDEX,
            seq.account.validation.INDEX,
        ),
    )


def cost(z):
    d = {}
    for k, q in stages.stages(z):
        if k in ("settle", "level", "release"):
            d[k] = q
        if k == "release":
            break
    return sustain.release(d["settle"], d["level"], d["release"])


def test(sp, u):
    z = ma.load(sp, u)
    take = z.current
    base = take.item
    c = cost(z)
    ref = ma.info()[st.key(sp, u)]
    k = ref["index"]
    _, m, b = base.spans[k]
    ix = np.flatnonzero(base.src.control.voiced[m:b]) + m
    last = ix[-max(1, len(ix) // 5) :]
    keep = np.ones(len(c.db), bool)
    keep[ix] = False
    pcm, rows = {}, {}
    for arm, opt in ARMS.items():
        item = sustain.protect(base, c, [k], **opt)
        if (
            item.src.control is not base.src.control
            or item.spans is not base.spans
            or item.src.seed != base.src.seed
        ):
            raise ValueError("Timing or tone changed")
        for field in ("magnitude_h", "magnitude_n"):
            if not np.array_equal(getattr(item.src, field)[keep], getattr(base.src, field)[keep]):
                raise ValueError("Outside edit")
        y = ex.render(item.src)
        h = pcm_hash(y)
        if arm == "base" and h != ref["pcm"]:
            raise ValueError("Baseline changed")
        pcm[arm] = h
        r = meters.measure(item, y, k, take.hz)
        r.update(
            last_hnr=float(np.mean(meters.probe.hnr(item.src)[last])),
            last_power=float(meters.db(np.mean(mixture.power(item.src)[last]))),
        )
        rows[arm] = r
    return dict(pcm=pcm, rows=rows)


def summary(rows):
    groups = {}
    for label, keys in seq.LAYOUT.items():
        group = [r for r in rows if r["uid"].rsplit("_", 1)[0] in keys]
        if len(group) != 4 * len(keys):
            raise ValueError("Missing contrast")
        g = {}
        for arm in ARMS:
            g[arm] = {}
            for k in FIELDS:
                values = np.array([r["rows"][arm][k] for r in group])
                if k in ("motion", "arc"):
                    values = values[::2] - values[1::2]
                g[arm][k] = float(values.mean())
        groups[label] = g
    return dict(groups=groups)


def show(q):
    for name in ("end", "mid"):
        for arm in ARMS:
            print(name, arm, np.round(list(q["groups"][name][arm].values())[:6], 3))


if __name__ == "__main__":
    panel.main(NAME, tag, seq.CASES, test, summary, show)
