"""W63b. Four phrases with fixed durations and shared lexical accents."""

from __future__ import annotations
import argparse
from ..c0_dynamics.public import pcm_hash
from ..c0_dynamics.corpus import read
from ..harmonic_study import flow
from ..register_study import playlist
from ..source_study import acting, articulation as ar, room, local_engine as le
from . import study as st, lines, transfer as tr, intent_audit as ia

NAME = "takes"
INDEX = st.DOCS / (NAME + "-audio.json")
PANELS = (
    ("98-Stay", "welt", "stay_neg", "raw", ("原版", "示警", "挽留", "试探")),
    ("99-Hand", "huo", "hand", "raw", ("原版", "命令", "安抚", "挽留")),
    ("100-Way", "zhuang", "path", "raw", ("原版", "提醒", "试探", "呼唤")),
    ("101-Again", "welt", "again", "guided", ("原版", "强撑", "挽留", "试探")),
)


def tag(record=False):
    tr.tag()
    return st.lock(NAME, (*tr.MODULES, NAME), record, (st.DOCS / "transfer.json",))


def draw(a, uid, method, labels):
    base = flow.voice(a, "moving")
    result = []
    for i, k in enumerate(labels):
        p = ia.purpose(a, uid, lines.ACTS[0] if k == "原版" else k)
        d = tr.frozen(a, p)
        if i == 0:
            orig = acting.command(a, p, base=base, d=d)
            grid = ar.plan(orig, ())
        v = tr.vary(a, p, d, "off" if k == "原版" else method)
        q = acting.command(a, p, base=base, d=v)
        result.append(room.render(orig, q, le.build(orig, q, "both"), grid))
    return result


def run(check):
    target = read(st.DOCS / "transfer.json")["pcm"]
    output = []
    for name, sp, uid, method, labels in PANELS:
        waves = draw(lines.setup(sp, uid), uid, method, labels)
        expected = target[st.key(sp, uid)]
        if len({len(y) for y in waves}) != 1:
            raise ValueError("Unequal takes")
        for k, y in zip(labels, waves, strict=True):
            h = expected["off"][lines.ACTS[0]] if k == "原版" else expected[method][k]
            if pcm_hash(y) != h:
                raise ValueError("Wrong transfer variant")
        row = playlist.publish(
            st.DEST, name, labels, waves, sp=sp, uid=uid, text=lines.TEXTS[uid], only_check=check
        )
        output.append(dict(**row, method=method))
        print(name, len(waves[0]), row["sha256"], flush=True)
    if check and not INDEX.is_file():
        raise FileNotFoundError(INDEX)
    st.preserve(INDEX, output)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=("record", "run", "verify", "report"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    print(tag(a.task == "record"))
    if a.task in ("run", "report"):
        run(a.task == "report")
