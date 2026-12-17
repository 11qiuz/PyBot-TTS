"""W75b. A separate reading-strength and a separate voiced-time instruction."""

from __future__ import annotations

from dataclasses import replace
import argparse
import numpy as np
from ..c0_dynamics.public import pcm_hash
from ..c0_dynamics.corpus import read
from ..source_study import ear, articulation, acting
from ..phrase_study import lexical
from ..register_study import playlist
from ..harmonic_study import examples as ex
from . import study as st, material as ma, support, sustain, meters

NAME = "last"
INDEX = st.DOCS / (NAME + "-audio.json")
DEPS = (*support.DEPS, NAME)
ORDER = ("short", "return", "base", "carry")
U = "t_0_0"


def tag(record=False):
    if support.tag() != read(support.INDEX)["version"]:
        raise ValueError("Support changed")
    return st.lock(
        NAME,
        DEPS,
        record,
        (
            ma.INDEX,
            support.INDEX,
            ear.LIB,
            support.seq.account.invariance.INDEX,
            support.seq.account.validation.INDEX,
        ),
    )


def lift(t, k, center, strength=0.62):
    if not 0.0 <= strength <= 1.0 or not 55.0 < center < 620.0:
        raise ValueError("Tone intensity or register")
    c = t.src.control
    old = ear.st(c.f0_hz)
    _, a, b = t.spans[k]
    ids = np.flatnonzero(c.voiced[a:b]) + a
    if len(ids) < 4:
        raise ValueError("No voiced target")
    delta = np.zeros(len(old))
    delta[ids] = np.clip(ear.st(center) + np.linspace(1.95, 2.14, len(ids)) - old[ids], -10, 7)
    shift = lexical.ramp(old, delta, c.voiced) * strength
    if not np.any(shift):
        return t
    src = acting.retune(t.src, shift)
    keep = shift == 0.0
    for name in ("magnitude_h", "magnitude_n"):
        getattr(src, name)[keep] = getattr(t.src, name)[keep]
    if (
        not np.array_equal(src.control.f0_hz[keep], c.f0_hz[keep])
        or np.any(shift[:a])
        or np.any(shift[b:])
    ):
        raise ValueError("Nonlocal pitch")
    return replace(t, src=src)


def voiced(t, k, size):
    _, a, b = t.spans[k]
    n = int(t.src.control.voiced[a:b].sum())
    if type(size) is not int or size < 1:
        raise ValueError("Invalid requested voicing")
    if n == size:
        return t
    plan = articulation.plan(t, [articulation.Length(k, k + 1, int(b - a + size - n), True)])
    out = articulation.warp(t, plan)
    articulation.verify(t, out, plan)
    start, stop = out.spans[k, 1:]
    if int(out.src.control.voiced[start:stop].sum()) != size:
        raise ValueError("Wrong voicing")
    return out


def turns(z, k):
    base = z.current.item
    hold = sustain.protect(base, support.cost(z), [k])
    short = lift(hold, k, float(z.data["center"]))
    a, b = z.data["r52grid"][k, 1:]
    n = int(z.fields["r52"].voiced[a:b].sum())
    long = voiced(short, k, n)
    return {"base": base, "carry": hold, "short": short, "return": long}


def build(check):
    z = ma.load("welt", U)
    ref = ma.info()[st.key("welt", U)]
    k = ref["index"]
    source = turns(z, k)
    reference = read(support.INDEX)["pcm"][st.key("welt", U)]
    waves = []
    report = {}
    prefix = source["base"].spans[k, 1]
    for name in ORDER:
        t = source[name]
        y = ex.render(t.src)
        if (
            name in ("base", "carry")
            and pcm_hash(y) != reference["base" if name == "base" else "both"]
        ):
            raise ValueError("Reconstruction")
        for key in ("magnitude_h", "magnitude_n"):
            if not np.array_equal(
                getattr(t.src, key)[:prefix], getattr(source["base"].src, key)[:prefix]
            ):
                raise ValueError("Changed preceding sound")
        waves.append(y)
        before = ref["index"]
        report[name] = dict(
            metrics=meters.measure(t, y, k, float(z.data["center"])),
            span=t.spans[before].tolist(),
        )
    row = playlist.publish(
        st.DEST, "126-Release", ORDER, waves, sp="welt", uid=U, text=ref["text"], only_check=check
    )
    return dict(files=[row], report=report)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=("record", "run", "report", "verify"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    h = tag(a.task == "record")
    print(h, flush=True)
    if a.task in ("run", "report"):
        if a.task == "report" and not INDEX.exists():
            raise FileNotFoundError(INDEX)
        if a.task == "run":
            st.DEST.mkdir(parents=True, exist_ok=True)
        data = build(a.task == "report")
        st.preserve(INDEX, dict(version=h, **data))
        print(data["files"][0]["sha256"])


if __name__ == "__main__":
    main()
