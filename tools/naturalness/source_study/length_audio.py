"""W60b. Demonstrate explicit duration separately from pauses and emotion."""

from __future__ import annotations
import argparse
from ..c0_dynamics.corpus import read
from ..register_study import playlist
from . import (
    study as st,
    repertoire as rep,
    direct,
    focus_test as ft,
    length_test as lt,
    local,
    focus_audio,
)

NAME = "length_audio"
INDEX = st.DOCS / (NAME + "-audio.json")
STATION = "[提醒，轻声]别出声。[停顿 415ms][含笑]你听，[停顿 300ms]第一班列车，已经到站了。"
UNTIL = ft.script("miss").replace("，", "，[停顿 415ms]")


def tag(record=False):
    lt.tag()
    focus_audio.tag()
    return st.lock(
        NAME,
        (*lt.MODULES, "focus_audio", NAME),
        record,
        (
            *rep.inputs(("miss",), rep.SP),
            st.DOCS / "length_test.json",
            focus_audio.INDEX,
            st.DEST / "renders/station.json",
        ),
        False,
    )


def draw(actor, sp, text, uid, path, check):
    q = actor.speak(text, strict=True, accent="protected")
    doc = q.receipt
    if path:
        wav = st.DEST / "renders" / (path + ".wav")
        info = wav.with_suffix(".json")
        if check and (not wav.is_file() or not info.is_file()):
            raise FileNotFoundError(path)
        q.save(wav, info)
    return (
        dict(
            sp=sp,
            uid=uid,
            script=text,
            source=path or "",
            sha256=doc["sha256"],
            lengths=doc["lengths"],
            rests=doc["rests"],
        ),
        q.audio,
        doc["text"],
    )


def publish(name, uid, takes, labels, check):
    meta, ys, texts = zip(*takes, strict=True)
    if len(set(texts)) != 1:
        raise ValueError("Different words")
    row = playlist.publish(
        st.DEST,
        name,
        labels,
        ys,
        sp="mixed" if len({q["sp"] for q in meta}) > 1 else "welt",
        uid=uid,
        text=texts[0],
        only_check=check,
    )
    print(row["file"], row["sha256"], flush=True)
    return dict(**row, timing=meta, seed=6391)


def stretch(first, second):
    t = UNTIL
    if first:
        t = t.replace("再也", "[时长 470ms]再也[/时长]")
    if second:
        t = t.replace("见不到你了", "[时长 930ms]见不到你了[/时长]")
    return t


def run(check):
    a = direct.Actor()
    takes = [
        draw(a, "welt", stretch(x, y), "miss", "welt-until" if x and y else None, check)
        for x, y in ((False, False), (True, False), (False, True), (True, True))
    ]
    if takes[0][0]["sha256"] != read(focus_audio.INDEX)[3]["takes"][0]["input_sha256"]:
        raise ValueError("Welt comparison differs")
    out = [publish("92-Tempo", "miss", takes, ("original", "470", "930", "both"), check)]
    matched = [takes[-1]]
    for sp in rep.SP[1:]:
        actor = direct.Actor(local.source(sp))
        matched.append(draw(actor, sp, stretch(True, True), "miss", sp + "-until", check))
    out.append(publish("93-Together", "miss", matched, ("Welt", "藿藿", "庄方怡"), check))
    scripts = [
        STATION,
        STATION.replace("第一班", "[时长 575ms]第一班[/时长]"),
        STATION.replace("一班", "[字长 175ms]一[韵长 155ms]班"),
    ]
    group = [
        draw(a, "welt", s, "station", name, check)
        for s, name in zip(scripts, (None, "first-train", "each-train"), strict=True)
    ]
    if group[0][0]["sha256"] != read(st.DEST / "renders/station.json")["sha256"]:
        raise ValueError("Changed train timing")
    out.append(publish("94-Train", "station", group, ("original", "575", "175-155"), check))
    if check and not INDEX.is_file():
        raise FileNotFoundError("Missing audio report")
    st.preserve(INDEX, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=("record", "verify", "run", "report"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    print(tag(a.task == "record"), flush=True)
    if a.task in ("run", "report"):
        run(a.task == "report")
