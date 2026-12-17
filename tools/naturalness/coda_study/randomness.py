"""W82a. Which generated source makes the cue vary at the intended fundamental?"""

from __future__ import annotations
from dataclasses import replace
from functools import lru_cache
import numpy as np

from ..c0_dynamics import excitation as xc
from ..c0_dynamics.corpus import read
from ..c0_dynamics.public import pcm_hash
from ..register_study import pulse_form as pulse
from ..harmonic_study import performance as pf, examples as ex
from ..segment_study import account, material as ma, frozen, support
from ..source_study import ear
from . import study as st, panel, schedule, pressure

NAME = "randomness"
INDEX = st.DOCS / (NAME + ".json")
DEPS = (*schedule.DEPS, NAME, "pressure")
CASES = tuple((s, u) for s in st.SP for _, u in schedule.CASES)
OFFSETS = (0, 29007, 48370, 89111, 130819)
STAGES = ("plain", "moving", "read")
FIELDS = (
    "found",
    "hit",
    "accurate_ms",
    "err",
    "corr",
    "inside",
    "low",
    "room",
    "dry",
    "hh",
    "nn",
    "hn",
    "pure",
    "aspiration",
    "interference",
    "air_lag",
    "balance",
)


def tag(record=False):
    if schedule.tag() != read(schedule.INDEX)["version"]:
        raise ValueError("Changed clock")
    return st.lock(
        NAME, DEPS, record, (schedule.INDEX, ma.INDEX, ear.LIB, account.INDEX, frozen.INDEX)
    )


@lru_cache(maxsize=1)
def old():
    return read(account.INDEX)["pcm"]


def stages(z, sp, k):
    v = z.current
    yield "plain", pf.time(xc.prepare(z.fields["r52"], int(z.data["seed"])), z.data["r52grid"])
    yield "moving", v.item
    yield "read", frozen.intervention(v, k, support.cost(z) if sp == "welt" else None, "read")[0]


def grid(t, k, center, offsets):
    s = t.src
    v = s.control.voiced
    a, b = t.spans[k, 1:]
    hashes = []
    raw = []
    for j in offsets:
        e = pulse.build(replace(s, seed=s.seed + j), "bands")
        h = pressure.components(e)
        air = pressure.fresh(e)
        row = []
        for offset in offsets:
            n = e.air if j == offset else air(s.seed + offset)
            y = pulse.iv.finish(s, h, n)
            hashes.append(pcm_hash(y))
            r = pressure.sample(s, t.spans[k], center, y, h, n)
            row.append([r[k0] for k0 in FIELDS])
        raw.append(row)
    if hashes[0] != pcm_hash(ex.render(s)):
        raise ValueError("Room anchor")
    return dict(samples=5 * int(v[a:b].sum()), data=raw), hashes


def test(s, u):
    z = ma.load(s, u)
    k = ma.CASES[u]["index"]
    h = old()[st.key(s, u)]
    anchors = dict(plain=h["000001"], moving=h["111111"])
    items = {}
    pcm = {}
    for name, t in stages(z, s, k):
        items[name], pcm[name] = grid(t, k, float(z.data["center"]), OFFSETS)
        if name in anchors and pcm[name][0] != anchors[name]:
            raise ValueError("Synthesis changed")
    return dict(pcm=pcm, items=items)


def anova(x):
    # Two-way finite-grid decomposition. A pulse-dependent turbulent aperture
    # also belongs to the pulse row. No assumption of independent frame errors.
    a = x.mean(2, keepdims=True)
    b = x.mean(1, keepdims=True)
    u = a.mean(1, keepdims=True)
    terms = np.stack(
        [
            a.reshape(len(x), -1).var(1),
            b.reshape(len(x), -1).var(1),
            np.mean((x - a - b + u) ** 2, (1, 2)),
        ],
        1,
    )
    total = np.mean((x - u) ** 2, (1, 2))
    if not np.allclose(terms.sum(1), total, atol=1e-12, rtol=1e-9):
        raise ValueError("Variance balance")
    return dict(
        mean=float(u.mean()),
        original=float(x[:, 0, 0].mean()),
        sd=float(np.sqrt(total.mean())),
        terms=terms.mean(0).tolist(),
        fraction=(terms.sum(0) / max(1e-12, total.sum())).tolist(),
        more_air=int(np.sum(terms[:, 1] > terms[:, 0])),
        span=float(np.mean(np.ptp(x, axis=(1, 2)))),
    )


def summary(rows):
    groups = {}
    for sp in st.SP:
        for label, js in dict(
            cards=(0,), end=(1, 5, 7), mid=(2, 3, 4, 6), other=tuple(range(1, 8))
        ).items():
            group = [r for r in rows if r["sp"] == sp and int(r["uid"][2]) in js]
            out = {}
            for name in STAGES:
                x = np.array([r["items"][name]["data"] for r in group])
                d = {k: anova(x[:, :, :, j]) for j, k in enumerate(FIELDS)}
                out[name] = d
            groups[sp + "_" + label] = out
    return dict(fields=FIELDS, offsets=OFFSETS, groups=groups)


def show(q):
    for label in ("welt_cards", "welt_end", "welt_other", "huo_other", "zhuang_other"):
        for name, d in q["groups"][label].items():
            print(
                label,
                name,
                round(d["hit"]["mean"], 3),
                [round(d[k]["sd"], 3) for k in ("hit", "corr", "pure")],
                np.round(d["corr"]["fraction"], 3),
            )


if __name__ == "__main__":
    panel.main(NAME, tag, CASES, test, summary, show)
