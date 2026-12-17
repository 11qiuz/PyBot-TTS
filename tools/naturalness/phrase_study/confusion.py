"""W66a. Reconstruct all eight reported syllables, then vary register and contour."""

from __future__ import annotations
import argparse
import numpy as np
from ..c0_dynamics.public import pcm_hash
from ..c0_dynamics.corpus import read
from ..harmonic_study import flow, mixture, performance as pf
from ..register_study import playlist
from ..source_study import ear, local_engine as le, articulation as ar, room
from . import study as st, lines, takes, transfer as tr, intent_audit as ia, syllable as sy

NAME = "confusion"
INDEX = st.DOCS / (NAME + ".json")
MODULES = (*tr.MODULES, "takes", "syllable", NAME)
CASES = {
    "hand": (2, "102-Hand", ("old", "rise", "low", "linked", "high")),
    "path": (4, "103-Way", ("old", "flat", "top", "down")),
}


def tag(record=False):
    takes.tag()
    return st.lock(
        NAME,
        MODULES,
        record,
        (st.DOCS / "feedback.md", takes.INDEX, st.DOCS / "transfer.json", ear.LIB),
    )


def modify(item, uid, key, center):
    if key == "old":
        return item
    ix = CASES[uid][0]
    if key == "linked":
        first = sy.tone(item, ix, center, "low", 0.95)
        return sy.tone(first, ix + 1, center, "rise", 0.90)
    return sy.tone(item, ix, center, key, 0.95 if uid == "hand" else 0.99)


def panel(sp, uid, method, labels, check):
    ix, name, modes = CASES[uid]
    a = lines.setup(sp, uid)
    base = flow.voice(a, "moving")
    c = base.control
    hz = float(np.median(c.f0_hz[c.voiced]))
    expected = read(st.DOCS / "transfer.json")["pcm"][st.key(sp, uid)]
    rows = {}
    sounds = []
    orig = None
    for label in ("moving", *labels):
        if label == "moving":
            raw = ref = pf.time(base, a.stage.t)
        else:
            k = lines.ACTS[0] if label == labels[0] else label
            p = ia.purpose(a, uid, k)
            d = tr.frozen(a, p)
            if orig is None:
                orig = tr.acting.command(a, p, base=base, d=d)
            ref = orig
            raw = tr.acting.command(
                a, p, base=base, d=tr.vary(a, p, d, "off" if label == labels[0] else method)
            )
        grid = ar.plan(ref, ())
        table = {}
        for key in (("old",) if label == "moving" else modes):
            q = modify(raw, uid, key, ear.st(hz))
            src = q.src
            if (
                not np.array_equal(q.spans, a.stage.t)
                or not np.array_equal(src.control.voiced, c.voiced)
                or not np.allclose(
                    mixture.power(src), mixture.power(raw.src), rtol=1e-7, atol=1e-15
                )
            ):
                raise ValueError("Tone diagnostic moved time, voicing or energy")
            y = room.render(ref, q, le.build(ref, q, "both"), grid)
            digest = pcm_hash(y)
            if key == "old":
                if label == "moving":
                    target = read(lines.INDEX)["cases"][sp][uid]["moving"]
                elif label == labels[0]:
                    target = expected["off"][lines.ACTS[0]]
                else:
                    target = expected[method][label]
                if digest != target:
                    raise ValueError("Wrong historical take")
            obs = ear.detect(y, q, a.words, hz)
            focus = sy.inspect(obs, q, ix)
            table[key] = dict(
                pcm=digest,
                focus=focus,
                start_end=sy.slope(focus),
                alt=sy.slope(focus, "alt"),
                words=obs.words[:, :5].tolist(),
                frames=len(y),
            )
            if label == labels[0] and key in modes[:4]:
                sounds.append(y)
        rows[label] = table
    item = playlist.publish(
        st.DEST, name, modes[:4], sounds, sp=sp, uid=uid, text=lines.TEXTS[uid], only_check=check
    )
    target = a.words[ix]
    return dict(
        audio=item,
        cases=rows,
        words=[w["pinyin"] for w in a.words],
        center=hz,
        index=ix,
        syllable=target["hanzi"],
    )


def run(token, check):
    out = {}
    for _, sp, uid, method, labels in takes.PANELS:
        if uid in CASES:
            r = panel(sp, uid, method, labels, check)
            out[uid] = r
            print(uid, [(label, x["old"]["focus"]["pitch"]) for label, x in r["cases"].items()])
    if check and not INDEX.exists():
        raise FileNotFoundError(INDEX)
    st.preserve(INDEX, dict(version=token, groups=out))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=("record", "verify", "run", "report"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    t = tag(a.task == "record")
    print(t, flush=True)
    if a.task in ("run", "report"):
        run(t, a.task == "report")
