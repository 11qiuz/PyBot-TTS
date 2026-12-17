"""W2 previews, including one labelled same-utterance C0 comparison."""

from __future__ import annotations
import argparse
from ..c0_dynamics.corpus import read, save
from ..c0_dynamics.control import analyse, clean
from ..c0_dynamics.render import speech
from ..c0_dynamics.public import examples, load_public
from . import cadence, register, calibrate, corpus, playlist

INDEX = corpus.DOCS / "timing-audio.json"


def panel():
    prof = calibrate.load("welt")
    pace = cadence.load("welt")
    by = {r.uid: r for r in examples() if r.sp == "welt"}
    for key, uid, txt in [
        ("05-Table", "f_103", "桌上那杯水已经凉了，我去给你换一杯。"),
        ("06-Pause", "f_108", "咱们先坐一会儿吧，等车来了我叫你。"),
    ]:
        ex = by[uid]
        c = load_public(ex, verify_pcm=True)
        modes = ("original", "both") if key == "05-Table" else ("uniform", "both")
        yield key, uid, txt, "text", ["W1 " + m for m in modes], [
            register.infer(cadence.transform(c, pace, m), ex.seed, prof) for m in modes
        ]
    r = corpus.rows("probe", "welt")[3]
    c = corpus.load(r, True)
    y = speech(c, r["seed"])
    z = register.infer(cadence.transform(c, pace), r["seed"], prof)
    # Only the last diagnostic segment uses controls analyzed from the same utterance.
    t = analyse(corpus.reference(r))
    c0 = speech(t, r["seed"])
    clean()
    yield "07-Diagnosis", r["uid"], r["text"], "text + C0", ["R5.2", "W1 + W2", "C0"], [y, z, c0]


def make(check=False):
    data = []
    for name, uid, txt, kind, labels, waves in panel():
        row = playlist.publish(
            corpus.DEST,
            name,
            labels,
            waves,
            sp="welt",
            uid=uid,
            text=txt,
            kind=kind,
            only_check=check,
        )
        data.append(row)
        print(name, [t["frames"] / 24000 for t in row["takes"]], flush=True)
    if not check and not INDEX.exists():
        save(INDEX, data)
    if read(INDEX) != data:
        raise ValueError("Changed W2 comparison")
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    make(p.parse_args().check)
