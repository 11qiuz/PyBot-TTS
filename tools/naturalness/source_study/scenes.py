"""W61c. Demonstrations at one preassigned seed through the text API."""

from __future__ import annotations
import argparse
from ..c0_dynamics.corpus import read
from . import study as st, repertoire as rep, local, room_test as rt, length_audio as la, take

NAME = "scenes"
INDEX = st.DOCS / (NAME + "-audio.json")
LINES = {
    "return": "[低落，轻微]我还以为，[停顿 415ms][时长 470ms]**再也**[/时长][时长 930ms]见不到你了[/时长]。[停顿 625ms][松口气]还好，[停顿 310ms][逐渐转为含笑]你*回来*了。",
    "walk": "[提醒，轻声]你听，[停顿 355ms][松口气]雨已经停了。[停顿 520ms][试探，轻柔]要不要，[停顿 225ms][逐渐转为含笑]一起出去*走走*？",
    "sound": "[提醒，轻声]等一下。[停顿 260ms][警告，低声]别开门。[停顿 520ms][轻声]你听，[停顿 400ms][紧张，轻微]外面好像**有人**。",
}
FILES = ("95-Return", "96-Walk", "97-Door")


def tag(record=False):
    rt.tag()
    la.tag()
    return st.lock(
        NAME,
        (*rt.MODULES, "focus_audio", "length_audio", "take", NAME),
        record,
        (*rep.inputs(("rain", "miss"), rep.SP), st.DOCS / "room_test.json", la.INDEX),
        False,
    )


def run(check):
    rows = {k: [] for k in LINES}
    for sp in rep.SP:
        actor = take.Actor(()) if sp == "welt" else take.Actor(local.source(sp))
        for uid, s in LINES.items():
            if uid == "sound" and sp != "welt":
                continue
            row = la.draw(actor, sp, s, uid, sp + "-" + uid, check)
            rows[uid].append(row)
            print(sp, uid, row[0]["sha256"], flush=True)
    panels = []
    for name, (uid, group) in zip(FILES, rows.items(), strict=True):
        labels = ("Welt",) if uid == "sound" else ("Welt", "藿藿", "庄方怡")
        panels.append(la.publish(name, uid, group, labels, check))
    if check and not INDEX.is_file():
        raise FileNotFoundError(INDEX)
    st.preserve(INDEX, panels)
    if len(read(INDEX)) != 3:
        raise ValueError("Incomplete panel")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=("record", "verify", "run", "report"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    print(tag(a.task == "record"), flush=True)
    if a.task in ("run", "report"):
        run(a.task == "report")
