"""W68c. Numbered, reproducible listening takes. No real audio allowed as input."""

from __future__ import annotations
import argparse
from ..c0_dynamics.corpus import read, fingerprint
from ..register_study import playlist
from ..source_study import local
from . import breathing, corpus, cues, drama, stage, study as st, timing as t

NAME = "passages"
INDEX = st.DOCS / (NAME + "-audio.json")
RECORD = st.DOCS / "timing.json"
MODULES = (*t.MODULES, NAME)
SELECT = {
    "113-Return": ("huo", "returning", ("flow",)),
    "114-Relief": ("zhuang", "relief", ("flow",)),
    "115-StepBack": ("welt", "back", ("flow",)),
    "116-AfterRain": ("zhuang", "rain", ("air", "flow")),
    "117-Hand": ("huo", "old_hand", ("flow",)),
    "118-Way": ("zhuang", "old_path", ("flow",)),
}


def tag(record=False):
    t.tag()
    return st.lock(NAME, MODULES, record, (RECORD, local.SOURCE))


def draw(sp, uid, k, target, check, engine=None):
    script = t.marked(uid)
    params = dict(clock="fixed", voice=t.VOICE, strict=True, air=k)
    if engine is None:
        a = corpus.setup(sp, drama.ALIAS.get(uid, uid))
        ident = dict(
            name="welt" if sp == "welt" else "local",
            sources=[] if sp == "welt" else [read(local.SOURCE)[sp]["sha256"]],
        )
        q = stage.from_plan(
            a, cues.compile_line(script), identity=ident, resonance=breathing.load(sp), **params
        )
    else:
        q = engine.speak(script, **params)
    if q.receipt["sha256"] != target:
        raise ValueError("Different than W68b")
    file = st.DEST / "renders" / ("-".join(("cue", sp, uid, k)))
    path, js = file.with_suffix(".wav"), file.with_suffix(".json")
    if not check:
        q.save(path, js)
    if fingerprint(path) != target or read(js) != q.receipt:
        raise ValueError("Listening take drift")
    print(sp, uid, k, target[:12], flush=True)
    return q


def run(check, live):
    expected = read(RECORD)["pcm"]
    cuts = {}
    for sp in st.SP:
        engine = stage.Actor(() if sp == "welt" else local.source(sp)) if live else None
        for name, (v, uid, keys) in SELECT.items():
            if sp == v:
                cuts[name] = [
                    draw(sp, uid, k, expected[st.key(sp, uid)][k], check, engine) for k in keys
                ]
    output = []
    for name, (sp, uid, keys) in SELECT.items():
        items = cuts[name]
        if len({len(q.audio) for q in items}) != 1:
            raise ValueError("Timing drift")
        output.append(
            playlist.publish(
                st.DEST,
                name,
                keys,
                [q.audio for q in items],
                sp=sp,
                uid=uid,
                text=items[0].receipt["text"],
                only_check=check,
            )
        )
    if check and not INDEX.exists():
        raise FileNotFoundError(INDEX)
    st.preserve(INDEX, output)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=("record", "verify", "run", "report", "live"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    print(tag(a.task == "record"), flush=True)
    if a.task in ("run", "report", "live"):
        run(a.task != "run", a.task == "live")
