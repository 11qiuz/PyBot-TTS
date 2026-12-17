"""W69e. Vary only the local voiced duration and excitation stream addressing."""

from __future__ import annotations
import numpy as np
from ..c0_dynamics.public import pcm_hash
from ..c0_dynamics.corpus import read
from ..harmonic_study import examples as ex
from ..source_study import articulation as ar, local_engine, room
from . import study as st, panel, clocks, trace

NAME = "length"
COMMON = ("rise", "flight", "clear", "far", "tomorrow_sky", clocks.ORIG)


def tag(record=False):
    if trace.tag() != read(trace.INDEX)["version"]:
        raise ValueError("Trace changed")
    return st.lock(NAME, (NAME, *trace.DEPS), record, (*trace.inputs(), trace.INDEX))


def render(base, k, frames, engine="local"):
    g = ar.plan(base, [ar.Length(int(k), int(k) + 1, int(frames), True)])
    t = ar.warp(base, g)
    ar.verify(base, t, g)
    if engine == "local":
        y = room.render(base, t, local_engine.build(base, t, "both"), g)
    elif engine == "serial":
        y = ex.render(t.src)
    else:
        raise ValueError("Invalid engine")
    if len(y) != base.src.control.n_samples + 120 * (
        frames - base.spans[k, 2] + base.spans[k, 1]
    ):
        raise ValueError("Incorrect duration")
    return t, y


def test(sp, uid):
    a, _ = clocks.read_plan(sp, uid)
    k = clocks.target(a)
    old = trace.prior()["pcm"][st.key(sp, uid)]
    pcm = {}
    data = {}
    for label, h in old.items():
        base = clocks.version(a, label)
        n = int(base.spans[k, 2] - base.spans[k, 1])
        lengths = dict(base=n, short=round(0.70 * n), long=round(1.45 * n))
        if uid in COMMON:
            lengths.update(common=25)
        records = {}
        for name, frames in lengths.items():
            for engine in ("local", "serial"):
                z = name if engine == "local" else name + "_serial"
                t, y = render(base, k, frames, engine)
                mark = pcm_hash(y)
                if frames == n and mark != h:
                    raise ValueError("Addressing mismatch in the identity " + z)
                pcm[label + "_" + z] = mark
                records[z] = dict(**trace.report(y, t.spans[k]), **clocks.aspiration(y, t, k))
        data[label] = records
    return dict(pcm=pcm, readings=data)


def difference(rows, x, y):
    out = {}
    for k in trace.MODES:
        d = np.array([u[x]["score"][k] - u[y]["score"][k] for u in rows])
        out[k] = dict(
            mean=float(d.mean()),
            abs=float(abs(d).mean()),
            median=float(np.median(d)),
            positive=int((d > 0).sum()),
        )
    return out


def summary(rows):
    sets = {}
    for sp in st.SP:
        f = [u["readings"]["moving"] for u in rows if u["sp"] == sp and u["uid"] != clocks.ORIG]
        common = [u for u in f if "common" in u]
        sets[sp] = dict(
            n=len(f),
            matched=len(common),
            long_short=difference(f, "long", "short"),
            random=difference(f, "long", "long_serial"),
            equal=difference(common, "common", "base"),
            anchors={
                p: [float(np.mean([z[p]["score"][k] for z in common])) for k in trace.MODES]
                for p in ("base", "common", "long", "short")
            },
        )
    return dict(groups=sets, readings={st.key(u["sp"], u["uid"]): u["readings"] for u in rows})


def show(q):
    for sp, g in q["groups"].items():
        print(sp, g["anchors"])


if __name__ == "__main__":
    panel.main(NAME, tag, clocks.SKY, test, summary, show)
