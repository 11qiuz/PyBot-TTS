"""W77b. Re-run the conditional map with local envelope, tail or BAP interventions."""

from __future__ import annotations
from unittest.mock import patch
import numpy as np
from ..articulation_study import axis
from ..c0_dynamics import excitation as xc
from ..c0_dynamics.corpus import read
from ..c0_dynamics.public import pcm_hash
from ..harmonic_study import examples as ex
from . import (
    study as st,
    material as ma,
    panel,
    regions,
    sequence as seq,
    stages as chain,
    travel_test as tt,
    meters,
)

NAME = "location"
INDEX = st.DOCS / (NAME + ".json")
DEPS = (*tt.DEPS, NAME)
ARMS = (*regions.ARMS, "sync")
FACTORS = ("voiced", "unvoiced", "bap")
FIELDS = ("motion", "arc", "path", "pole")
LABELS = ("immediate", "complete")


def tag(record=False):
    if tt.tag() != read(tt.INDEX)["version"]:
        raise ValueError("Travel changed")
    return st.lock(
        NAME,
        DEPS,
        record,
        (tt.INDEX, ma.INDEX, seq.INDEX, axis.trace.validation.INDEX, axis.invariance.INDEX),
    )


class Intervention:
    def __init__(self, z, k):
        self.words = z.words
        self.span = z.data["spans"]
        self.start, self.stop = self.span[k, 1:]
        self.c = z.fields["r52"]
        self.seed = int(z.data["seed"])
        self.legacy = z.data["legacy"]
        self.t = chain.lingual.project(self.legacy, self.c, z.data["scale"])
        self.u = chain.retime.apply(self.c, z.data["scale"])
        self.apply = chain.ap.realize
        self.actual = self.predict(self.t)
        self.corrected = self.predict(self.span)

    def predict(self, t):
        return chain.spoken.step(chain.ap.source(self.u, self.words, t), chain.rec.BASE.move)

    def modify(self, c, delta, params, arm):
        if not np.array_equal(self.u.voiced, c.voiced) or not np.allclose(
            delta, self.actual, rtol=0, atol=1.0e-10
        ):
            raise ValueError("Unexpected input to motion")
        q = self.apply(c, delta, params)
        ix = np.arange(self.start, self.stop)
        if arm == "sync":
            r = self.apply(c, self.corrected, params)
            q.log_env[ix] = r.log_env[ix]
            q.bap[ix] = r.bap[ix]
        else:
            on, off, bap = map(int, arm)
            v = c.voiced[ix]
            reset = ix[np.where(v, not on, not off)]
            q.log_env[reset] = c.log_env[reset]
            if not bap:
                q.bap[ix] = c.bap[ix]
        return q

    def make(self, arm):
        x = self.modify(self.u, self.actual, chain.ap.Gains(1.0, 0.0, 0.0, 0.42), arm)
        yield "immediate", xc.prepare(x, self.seed)
        count = 0

        def patched(c, delta, params):
            nonlocal count
            count += 1
            return self.modify(c, delta, params, arm)

        with patch.object(chain.ap, "realize", patched):
            a = chain.m.setup(self.c, self.seed, self.words, self.legacy)
            full = chain.flow.voice(a, "moving")
        if count < 3:
            raise ValueError("Incomplete path")
        yield "complete", full


def test(sp, u):
    z = ma.load(sp, u)
    k = ma.CASES[u]["index"]
    x = Intervention(z, k)
    r = read(seq.INDEX)["pcm"][st.key(sp, u)]
    pcm = {}
    out = {j: {} for j in LABELS}
    v = z.current.item.src.control.voiced[x.start : x.stop]
    last = np.flatnonzero(v)[-1] + 1
    for arm in ARMS:
        for name, src in x.make(arm):
            y = ex.render(src)
            label = name + "_" + arm
            pcm[label] = pcm_hash(y)
            if arm == "111" and pcm[label] != r["motion" if name == "immediate" else "flow"]:
                raise ValueError("True intervention endpoint")
            s = x.span[k]
            h = src.control
            v0 = z.current.item.src.control
            q = axis.measure(y, s)
            ids = np.flatnonzero(h.voiced[x.start : x.stop]) + x.start
            q["agreement"] = int(np.count_nonzero(h.voiced != v0.voiced))
            q["correlation"] = float(np.mean(meters.repeat(y, ids, h.f0_hz[ids])))
            q["level"] = float(
                meters.db(
                    np.mean(y[x.start * meters.HOP : x.stop * meters.HOP].astype(float) ** 2)
                )
            )
            out[name][arm] = q
    return dict(
        pcm=pcm,
        readings=out,
        offset=(x.t[k] - x.span[k]).tolist(),
        length=len(v),
        tail=len(v) - int(last),
        unvoiced=int((~v).sum()),
    )


def compare(d, us, letter, stage):
    rows = []
    for u in us:
        a, b = [d[u + "_" + str(2 * letter + col)]["readings"][stage] for col in (0, 1)]
        rows.append([[a[r][k] - b[r][k] for k in FIELDS] for r in ARMS])
    x = np.asarray(rows)
    at = np.stack([regions.effects(v) for v in x])
    q = x.mean(0)
    return {
        k: dict(
            cells=dict(zip(ARMS, q[:, i].tolist())),
            change=dict(zip(FACTORS, at[:, :, i].mean(0).tolist())),
            negative=dict(zip(FACTORS, (at[:, :, i] < 0).sum(0).tolist())),
            sync=float(q[8, i] - q[7, i]),
            better=int((x[:, 8, i] > x[:, 7, i]).sum()),
        )
        for i, k in enumerate(FIELDS)
    }


def summary(rows):
    d = {r["uid"]: r for r in rows}
    layout = {**seq.LAYOUT, "other": tuple(f"t_{i}" for i in range(1, 8))}
    groups = {
        label: {
            name: {letter: compare(d, us, i, name) for i, letter in enumerate(("t", "d"))}
            for name in LABELS
        }
        for label, us in layout.items()
    }
    return dict(
        groups=groups,
        shifts={r["uid"]: [r[k] for k in ("offset", "length", "unvoiced", "tail")] for r in rows},
    )


def show(q):
    for name in ("other", "cards"):
        for letter, g in q["groups"][name]["complete"].items():
            for k in ("motion", "arc"):
                print(name, letter, k, np.round([*g[k]["change"].values(), g[k]["sync"]], 3))


if __name__ == "__main__":
    panel.main(NAME, tag, seq.CASES, test, summary, show)
