"""W57b. Identical silence instructions across voices and edits of a single pause."""

from __future__ import annotations
import argparse
from ..register_study import playlist
from . import study as st, repertoire as rep, parts, acting, rests, pause_plan as pp, pauses

NAME = "time_audio"
PLAYS = (
    ("84-Rain", "rain", (325, 535, 385)),
    ("85-Warning", "lightning", (145, 250, 140)),
)
INDEX = st.DOCS / (NAME + "-audio.json")


def tag(record=False):
    pauses.tag()
    return st.lock(
        NAME,
        (*pauses.MODULES, NAME),
        record,
        (st.DOCS / "pauses.json", *rep.inputs(("rain", "lightning"), rep.SP)),
        False,
    )


def cross(name, uid, gaps, check):
    script = pp.compile_script(parts.SCENE[uid])
    req = tuple(pp.Rest.ms(r.after, d) for r, d in zip(script.rests, gaps, strict=True))
    ys = []
    records = []
    for sp in rep.SP:
        a, r = rep.material(sp, uid)
        item, _ = acting.perform(a, script.annotated)
        take = rests.render(item, req)
        if any(e.stop - e.start != e.requested for e in take.events):
            raise ValueError("Inexact rest")
        ys.append(take.y)
        records.append(dict(sp=sp, pauses=[pauses.info(take.y, e) for e in take.events]))
    labels = ("Welt", "藿藿", "庄方怡")
    x = playlist.publish(
        st.DEST, name, labels, ys, sp="mixed", uid=uid, text=script.text, only_check=check
    )
    return dict(**x, directions=script.annotated, seed=int(a.plan.seed), timing=records)


def local_edit(check):
    sp, uid, name = "welt", "rain", "86-OnePause"
    script = pp.compile_script(parts.SCENE[uid])
    a, r = rep.material(sp, uid)
    item, _ = acting.perform(a, script.annotated)
    ys = []
    records = []
    first = None
    for d in (165, 485, 795):
        req = tuple(
            pp.Rest.ms(r.after, value)
            for r, value in zip(script.rests, (d, 535, 385), strict=True)
        )
        take = rests.render(item, req)
        if first is None:
            first = take
        else:
            pauses.check_edit(first, take)
        ys.append(take.y)
        records.append(dict(sp=sp, pauses=[pauses.info(take.y, e) for e in take.events]))
    x = playlist.publish(
        st.DEST,
        name,
        ("165", "485", "795"),
        ys,
        sp=sp,
        uid=uid,
        text=script.text,
        only_check=check,
    )
    return dict(**x, directions=script.annotated, seed=int(a.plan.seed), timing=records)


def run(check):
    if not check:
        st.DEST.mkdir(parents=True, exist_ok=True)
    rows = [cross(*p, check) for p in PLAYS] + [local_edit(check)]
    for row in rows:
        print(row["file"], row["sha256"], flush=True)
    if check and not INDEX.exists():
        raise FileNotFoundError("Missing audio manifest")
    st.preserve(INDEX, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=("record", "verify", "run", "report"))
    parser.add_argument("--workers", type=int, default=1)
    a = parser.parse_args()
    print(tag(a.task == "record"), flush=True)
    if a.task in ("run", "report"):
        run(a.task == "report")
