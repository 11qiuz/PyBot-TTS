"""W67c. Context and intensity, with all audition cuts regenerated from text."""

from __future__ import annotations
import argparse
from ..c0_dynamics.corpus import read, fingerprint
from ..register_study import playlist
from ..source_study import timed, local
from . import study as st, corpus, player, drama as d, readback as rb

NAME = "strong"
INDEX = st.DOCS / (NAME + "-audio.json")
RECORD = st.DOCS / "readback.json"
MODULES = (*rb.MODULES, "player", NAME)
ROLES = {
    "off": player.Voice(1.16),
    "global": player.Voice(1.16, core="global"),
    "baseline": player.Voice(0.0),
}
SCENES = {
    "108-Home": (("welt", "home", "baseline"), ("welt", "home", "global")),
    "109-Return": (("huo", "returning", "baseline"), ("huo", "returning", "global")),
    "110-Stop": (("zhuang", "touch_low", "off"), ("zhuang", "touch", "off")),
    "111-Wait": (("zhuang", "rain_hold", "global"), ("zhuang", "rain", "global")),
    "112-Bridge": tuple((sp, "shout", "off") for sp in st.SP),
}


def tag(record=False):
    rb.tag()
    return st.lock(NAME, MODULES, record, (RECORD, local.SOURCE))


def take(sp, uid, key, target, check, engine=None):
    text = d.SCRIPTS[uid]
    voice = ROLES[key]
    stem = st.DEST / "renders" / (sp + "-" + uid + "-" + key)
    wav, js = stem.with_suffix(".wav"), stem.with_suffix(".json")
    if engine is None:
        ident = dict(
            name="welt" if sp == "welt" else "local",
            sources=[] if sp == "welt" else [read(local.SOURCE)[sp]["sha256"]],
        )
        a = corpus.setup(sp, d.ALIAS.get(uid, uid))
        s, req = timed.parse(text)
        q = player.render(a, s, req, identity=ident, text=text, voice=voice, strict=True)
    else:
        q = engine.speak(text, voice=voice, strict=True)
    if q.receipt["sha256"] != target:
        raise ValueError("No match to W67b")
    if not check:
        q.save(wav, js)
    if fingerprint(wav) != target or read(js) != q.receipt:
        raise ValueError("Different output or receipt")
    print(sp, uid, key, target[:9], flush=True)
    return q.audio, q.receipt


def run(check, live):
    expected = read(RECORD)["pcm"]
    readings = {}
    for sp in st.SP:
        engine = player.Actor(() if sp == "welt" else local.source(sp)) if live else None
        for group in SCENES.values():
            for v, u, k in group:
                if v == sp:
                    readings[v, u, k] = take(v, u, k, expected[st.key(v, u)][k], check, engine)
    output = []
    for name, group in SCENES.items():
        waves, docs = zip(*(readings[g] for g in group), strict=True)
        if (
            len({q["text"] for q in docs}) != 1
            or len({tuple(r["milliseconds"] for r in q["rests"]) for q in docs}) != 1
        ):
            raise ValueError("Different script or pause")
        speakers = {g[0] for g in group}
        if len({g[:2] for g in group}) == 1 and len({len(y) for y in waves}) != 1:
            raise ValueError("Time drift")
        output.append(
            playlist.publish(
                st.DEST,
                name,
                ["-".join(t) for t in group],
                waves,
                sp=group[0][0] if len(speakers) == 1 else "panel",
                uid=group[-1][1],
                text=docs[0]["text"],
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
        run(a.task != "run", a.task != "report")
