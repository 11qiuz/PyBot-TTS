"""Text-only materials shared by listening studies and independent checks."""

from __future__ import annotations
from ..c0_dynamics.corpus import read
from ..c0_dynamics.public import pcm_hash
from ..register_study import playlist
from ..harmonic_study import examples as ex
from . import study as st, texts, local, score, parts, acting

MODULES = (
    "score",
    "direction",
    "intonation",
    "acting",
    "parts",
    "texts",
    "speakers",
    "local",
    "repertoire",
)
SP = ("welt", *local.LABELS)


def inputs(ids, speakers=("welt",)):
    files = [texts.INDEX, *score.inputs(), *sorted(st.hs.DOCS.glob("*.npz"))]
    if "welt" in speakers:
        files.extend(texts.path(k) for k in ids if k in texts.LINES)
    if any(k in local.LABELS for k in speakers):
        files.extend((local.SOURCE, local.INDEX))
        files.extend(
            local.file(s, k)
            for s in speakers
            if s in local.LABELS
            for k in ids
            if k in local.PROMPTS
        )
    return tuple(files)


def material(sp, uid):
    if sp == "welt":
        return texts.state(uid), read(texts.INDEX)["cases"][uid]
    return local.state(sp, uid), read(local.INDEX)["cases"][sp][uid]


def script(key, uid, text):
    if key == "scene":
        line = parts.SCENE[uid]
    elif key == "moving":
        line = text
    else:
        line = "[" + key + "]" + text
    if score.plain(score.parse(line)) != text:
        raise ValueError("Changed words or punctuation")
    return line


def readout(a, r, uid, key):
    q = script(key, uid, r["text"])
    x, _ = acting.perform(a, q, which="moving" if key == "moving" else "full")
    y = ex.render(x.src)
    if key == "moving" and pcm_hash(y) != r["moving"]:
        raise ValueError("Wrong baseline")
    return y, q


def recital(sp, uid, keys, name, check=False):
    a, r = material(sp, uid)
    ys, lines = zip(*(readout(a, r, uid, k) for k in keys), strict=True)
    if not check:
        st.DEST.mkdir(parents=True, exist_ok=True)
    doc = playlist.publish(
        st.DEST, name, keys, ys, sp=sp, uid=uid, text=r["text"], only_check=check
    )
    return dict(**doc, seed=int(a.plan.seed), directions=lines)
