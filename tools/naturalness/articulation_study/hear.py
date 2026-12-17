"""W72c. Fixed-clock speech, onset vs rime and an unlabeled oral test."""

from __future__ import annotations
import argparse
import numpy as np
from ..c0_dynamics.corpus import read
from ..c0_dynamics.public import pcm_hash
from ..harmonic_study import performance as pf, examples as ex
from ..register_study import playlist
from . import cards, study as st, axis, bend, capture, clocks, contrast, mapping, mobility

NAME = "hear"
INDEX = st.DOCS / (NAME + "-audio.json")
DEPS = (*contrast.DEPS, "mobility", NAME)
SKY = ("119-Sky", ("base", "follow"))
FLIGHT = ("120-Flight", ("joint", "base", "release"))
ORDER = (2, 0, 3, 1)
DICTATION = "121-Cards"


def tag(record=False):
    if (
        read(contrast.INDEX)["version"] != contrast.tag()
        or read(mobility.INDEX)["version"] != mobility.tag()
    ):
        raise ValueError("Fixed table changed")
    return st.lock(
        NAME,
        DEPS,
        record,
        (
            *mapping.inputs(),
            cards.INDEX,
            capture.INDEX,
            contrast.INDEX,
            mobility.INDEX,
            clocks.INDEX,
            axis.invariance.INDEX,
            axis.INDEX,
        ),
    )


def original():
    # This is #67 take two. Project through the additional diction timing.
    a, t = mapping.generate("welt", clocks.ORIG, False)
    c, _, w, _ = mapping.base("welt", clocks.ORIG)
    raw, d = capture.load("welt", clocks.ORIG)
    p = bend.project(d["dt"], c.voiced, a.stage.scale)
    z = clocks.version(a, "diction")
    spans = np.searchsorted(z.pos, t.spans - 0.5)
    v = pf.Reading(z.src, spans, z.pos)
    hz = axis.center(raw["aligned"])
    field = bend.coordinates(raw["native"], hz, pf.interp(p, z.pos), v)
    return cards.Take(w, v, field, hz)


def single(t, k, arm):
    z, units, changes = contrast.edit(t, [k], arm)
    y = ex.render(z.src)
    if not np.array_equal(t.item.spans, z.spans) or not np.array_equal(
        t.item.src.control.f0_hz, z.src.control.f0_hz
    ):
        raise ValueError("Changed time or tone")
    desc = dict(
        modified=units,
        stops=changes,
        position=k,
        span=z.spans[k].tolist(),
        rime=axis.measure(y, z.spans[k]),
        **clocks.aspiration(y, z, k),
    )
    return y, desc


def publish(name, uid, text, labels, takes, check):
    d = playlist.publish(
        st.DEST,
        name,
        labels,
        [r[0] for r in takes],
        uid=uid,
        sp="welt",
        text=text,
        only_check=check,
    )
    d["measurements"] = [r[1] for r in takes]
    print(d["file"], d["sha256"], flush=True)
    return d


def comparisons(check):
    a, t, delta = mobility.materials("welt", "flight")
    u = cards.Take(a.words, t, delta, 0.0)
    for (name, labels), uid, record, text in (
        (SKY, clocks.ORIG, original(), clocks.origin()["text"]),
        (FLIGHT, "flight", u, cards.corp.TEXTS["flight"]),
    ):
        k = clocks.target(record)
        takes = [single(record, k, arm) for arm in labels]
        base = read(st.DOCS / "clocks.json")["pcm"][st.key("welt", uid)]
        if (
            pcm_hash(takes[labels.index("base")][0])
            != base["diction" if uid == clocks.ORIG else "moving"]
        ):
            raise ValueError("Changed historical reading")
        yield publish(name, uid, text, labels, takes, check)
    takes = []
    rows = read(contrast.INDEX)["pcm"]
    labels = []
    for i in ORDER:
        u = f"t_0_{i}"
        t = cards.load("welt", u)
        q = cards.CASES[u]
        desc = single(t, q["index"], "joint")
        if pcm_hash(desc[0]) != rows[st.key("welt", u)]["joint"]:
            raise ValueError("Unseen test changed")
        takes.append(desc)
        labels.append(q["letter"])
    yield publish(DICTATION, "cards", "下一个字是……", labels, takes, check)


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
            st.DEST.mkdir(exist_ok=True, parents=True)
        rows = list(comparisons(a.task == "report"))
        st.preserve(INDEX, dict(version=h, files=rows))


if __name__ == "__main__":
    main()
