"""W65c. Three listening contexts, plus an exact-clock comparison."""

from __future__ import annotations
import argparse
from ..c0_dynamics.corpus import read, fingerprint
from ..register_study import playlist
from ..source_study import local
from . import study as st, lines, actor, dialog as d, dialog_check as dc

NAME = "encounters"
INDEX = st.DOCS / (NAME + "-audio.json")
RECORD = st.DOCS / "dialog_check.json"
TRIPLES = (("104-Rain", "walk"), ("105-Road", "ask"), ("106-Outside", "sound"))
CLOCK = ("107-Stay", "stay_neg", ("old", "fixed_air", "perform"))
MODULES = (*dc.MODULES, NAME)


def tag(record=False):
    dc.tag()
    return st.lock(NAME, MODULES, record, (RECORD, local.SOURCE))


def draw(sp, uid, key, ref, check, live=None):
    text = d.SCRIPTS[uid]
    style = d.ARMS[key]
    file = st.DEST / "renders" / (sp + "-" + uid + "-" + key)
    wav, js = file.with_suffix(".wav"), file.with_suffix(".json")
    if live is None:
        a, s = d.prepare(sp, uid)
        ident = dict(
            name="welt" if sp == "welt" else "local",
            sources=[] if sp == "welt" else [read(local.SOURCE)[sp]["sha256"]],
        )
        t = actor.stage(a, s, style)
        _, z = actor.emit(s, t, True)
        q = actor.output(
            a, s, t, z, identity=ident, text=text, style=style, mode="auto", timing="shared"
        )
    else:
        q = live.speak(text, style=style, strict=True)
    target = ref[st.key(sp, uid)][key]
    if q.receipt["sha256"] != target:
        raise ValueError("Audio inconsistent with W65b")
    if not check:
        q.save(wav, js)
    if fingerprint(wav) != target or read(js) != q.receipt:
        raise ValueError("Different output or receipt")
    print(sp, uid, key, target[:12], flush=True)
    return q.audio


def run(check, live):
    expected = read(RECORD)["pcm"]
    data = {uid: [] for _, uid in TRIPLES}
    group = []
    for sp in st.SP:
        engine = actor.Actor(() if sp == "welt" else local.source(sp)) if live else None
        for _, uid in TRIPLES:
            data[uid].append(draw(sp, uid, "perform", expected, check, engine))
        if sp == "welt":
            group = [draw(sp, CLOCK[1], k, expected, check, engine) for k in CLOCK[2]]
    out = []
    for name, uid in TRIPLES:
        labels = [st.NAMES[k] for k in st.SP]
        out.append(
            playlist.publish(
                st.DEST,
                name,
                labels,
                data[uid],
                sp="panel",
                uid=uid,
                text=lines.TEXTS[uid],
                only_check=check,
            )
        )
    if len(group[0]) != len(group[1]):
        raise ValueError("Clock change")
    out.append(
        playlist.publish(
            st.DEST,
            CLOCK[0],
            CLOCK[2],
            group,
            sp="welt",
            uid=CLOCK[1],
            text=lines.TEXTS[CLOCK[1]],
            only_check=check,
        )
    )
    if check and not INDEX.exists():
        raise FileNotFoundError(INDEX)
    st.preserve(INDEX, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=("record", "verify", "run", "report", "live"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    print(tag(a.task == "record"), flush=True)
    if a.task in ("run", "report", "live"):
        run(a.task != "run", a.task != "report")
