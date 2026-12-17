"""W59b. Short controlled comparisons and an additional emotional scene."""

from __future__ import annotations
import argparse
from ..c0_dynamics.corpus import read
from ..c0_dynamics.public import pcm_hash
from ..register_study import playlist
from ..harmonic_study import examples as ex
from . import (
    study as st,
    focus,
    focus_test as ft,
    ensemble,
    repertoire as rep,
    pauses,
    rests,
    pause_plan as pp,
    time_audio,
)

NAME = "focus_audio"
INDEX = st.DOCS / (NAME + "-audio.json")
RAIN = ("87-Welt-Stars", "88-Huo-Stars", "89-Zhuang-Stars")
PLAYS = tuple(
    (n, "rain", (s, s), ("full", "protected"), (325, 535, 385))
    for n, s in zip(RAIN, rep.SP, strict=True)
) + (
    ("90-Until", "miss", rep.SP, ("protected",) * 3, (415,)),
    ("91-Choice", "stay", ("welt",) * 3, ("plain", "full", "protected"), (395, 280)),
)


def tag(record=False):
    ft.tag()
    time_audio.tag()
    return st.lock(
        NAME,
        (*ft.MODULES, *pauses.MODULES, "time_audio", NAME),
        record,
        (
            *rep.inputs(("rain", "stay", "miss"), rep.SP),
            time_audio.INDEX,
            st.DOCS / "focus_test.json",
        ),
        False,
    )


def play(name, uid, speakers, keys, gaps, check):
    plan = pp.compile_script(ft.script(uid))
    req = tuple(pp.Rest.ms(z.after, ms) for z, ms in zip(plan.rests, gaps, strict=True))
    expected = read(st.DOCS / "focus_test.json")["pcm"]
    rows = []
    ys = []
    for sp, k in zip(speakers, keys, strict=True):
        a, _ = rep.material(sp, uid)
        item = focus.render(a, focus.prepare(a, plan.parts), k)
        origin = pcm_hash(ex.render(item.src))
        if [origin] != expected[ensemble.key(sp, uid)][k]:
            raise ValueError("Focus controls changed")
        result = rests.render(item, req, strict=True)
        if uid == "rain" and k == "full":
            take = read(time_audio.INDEX)[0]["takes"][rep.SP.index(sp)]
            if pcm_hash(result.y) != take["input_sha256"]:
                raise ValueError("Original performance changed")
        ys.append(result.y)
        rows.append(
            dict(
                sp=sp,
                path=k,
                original=origin,
                rests=[pauses.info(result.y, g) for g in result.events],
            )
        )
    single = len(set(speakers)) == 1
    row = playlist.publish(
        st.DEST,
        name,
        keys if single else ("Welt", "藿藿", "庄方怡"),
        ys,
        sp=speakers[0] if single else "mixed",
        uid=uid,
        text=plan.text,
        only_check=check,
    )
    print(row["file"], row["sha256"], flush=True)
    return dict(**row, directions=plan.annotated, timing=rows, seed=int(a.plan.seed))


def run(check):
    rows = [play(*p, check) for p in PLAYS]
    if check and not INDEX.is_file():
        raise ValueError("Missing manifest")
    st.preserve(INDEX, rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=("record", "verify", "run", "report"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    print(tag(a.task == "record"), flush=True)
    if a.task in ("run", "report"):
        run(a.task == "report")
