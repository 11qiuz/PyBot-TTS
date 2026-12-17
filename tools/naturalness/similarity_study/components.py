"""SV8. Same references and text. Recompile both rendering paths under both clocks."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import patch
import argparse
import itertools
import numpy as np
from ..c0_dynamics.control import stream, clean
from ..c0_dynamics.public import pcm_hash
from ..register_study import recital, retime, lingual
from ..segment_study import exchange
from ..source_study import speakers, ear
from . import study as st, synthesis as syn, registry as reg, acoustic, enrollment as en, crossing

NAME = "components"
FILE = st.DOCS / (NAME + ".json")
DEST = st.CACHE / NAME
AXES = exchange.AXES[:-1]
ARMS = tuple("".join(a) for a in itertools.product("01", repeat=5))
OLD = "00000"
NEW = "11111"
SHIFT = ("generic_match", "dedicated_match")


def tag(record=False):
    if (
        en.tag() != st.read(en.INDEX)["version"]
        or crossing.tag() != st.read(crossing.INDEX)["version"]
    ):
        raise ValueError("Changed parent")
    return st.lock(
        NAME,
        [
            st.HERE / (k + ".py")
            for k in (NAME, "enrollment", "crossing", "acoustic", "registry", "synthesis")
        ]
        + [
            en.INDEX,
            st.DOCS / "enrollment-lock.json",
            reg.path("main"),
            reg.REFS,
            ear.LIB,
            st.DOCS / "crossing-lock.json",
            st.DOCS / "judge-lock.json",
        ],
        record,
    )


def speakers_pair():
    return (
        syn.speak.Actor(tuple(Path(k["wav"]) for k in syn.add_prompt("native12"))),
        syn.enroll("welt"),
    )


def registered():
    cases = [r for r in syn.prompts() if r["corpus"] in reg.FOCUS]
    main = st.read(reg.path("main"))["rows"]
    generic = st.read(en.INDEX)["rows"]
    refs = {}
    for r in main:
        if r["target"] == "welt" and r["arm"] in ("read", "r52") and r["corpus"] in reg.FOCUS:
            refs[r["uid"], 1, r["arm"]] = r
    for r in generic:
        if r["source_id"] == "native12" and r["corpus"] in reg.FOCUS:
            refs[r["uid"], 0, r["method"]] = r
    if len(cases) != 22 or len(refs) != 88:
        raise ValueError("Wrong registered population")
    return refs, cases


def read(who, idx, row):
    p, y = syn.compile_once(who, ("native12", "welt")[idx], row["text"], row["seed"])
    q, s = syn.plain(who, p)
    return p, q, s, pcm_hash(y)


def endpoints(who, row, refs):
    first, second = (read(who[i], i, row) for i in (0, 1))
    for j, (p, q, s, old) in enumerate((first, second)):
        ref = refs[row["uid"], j, "read"]
        if (old, q.receipt["sha256"], q.receipt["seed"]) != (
            refs[row["uid"], j, "r52"]["sha256"],
            ref["sha256"],
            ref["seed"],
        ):
            raise ValueError("Old condition failed to reproduce")
    # Recompute the native generic plan using the dedicated clock at the
    # control stage, prior to the new moving and read operations.
    scale = second[0].plan.stage.scale.copy()
    setup = speakers.setup

    def retimed(info):
        c, s, w, t = info
        u = retime.apply(c, scale)
        assigned = lingual.project(t, c, scale)
        out = setup((u, s, w, assigned))
        return replace(out, stage=SimpleNamespace(t=assigned, scale=scale))

    with patch.object(speakers, "setup", retimed) as hook:
        faster = read(who[0], 0, row)
    with patch.object(recital, "clock", return_value=np.ones_like(scale)) as hook2:
        slower = read(who[1], 1, row)
    if (
        hook is not retimed
        or hook2.call_count != 1
        or faster[3] != first[3]
        or slower[3] != second[3]
    ):
        raise ValueError("Base changed with clock")
    combos = ((first, slower), (faster, second))
    pairs = []
    meta = []
    for clock, (x, y) in enumerate(combos):
        if x[1].receipt["units"] != y[1].receipt["units"] or not np.array_equal(
            x[0].spans, y[0].spans
        ):
            raise ValueError("Different timing " + row["uid"])
        pair = exchange.Pair(clock, x[0].spans, x[2], y[2])
        pairs.append(pair)
        meta.append(
            dict(
                units=x[1].receipt["units"],
                frames=len(x[1].audio),
                voiced=st.token(x[2].control.voiced.tolist()),
                clean=[o[1].receipt["sha256"] for o in (x, y)],
            )
        )
    return pairs, meta


def armname(k):
    return "s" + k if k in ARMS else k


def material(pairs, k):
    if k in ARMS:
        t = int(k[0])
        src = pairs[t].exchange(k + "1")
        if not np.array_equal(src.control.voiced, pairs[t].old.control.voiced):
            raise ValueError("Voicing drift")
        return src, t, dict(**crossing.commands(src), guarded=0, shift_st=0.0)
    s = int(k == SHIFT[1])
    if k not in SHIFT:
        raise ValueError("Unknown treatment")
    ends = (pairs[0].old, pairs[1].new)
    source, info = crossing.shift(ends[s], crossing.commands(ends[1 - s])["median"])
    return source, s, info


def run_case(who, r, refs, pilot=False):
    pairs, meta = endpoints(who, r, refs)
    result = {}
    for k in (*ARMS, *SHIFT):
        src, t, info = material(pairs, k)
        y = syn.ex.render(src)
        h = pcm_hash(y)
        if len(y) != meta[t]["frames"] or src.seed != r["seed"]:
            raise ValueError("Clock drift")
        if k in ARMS and len(set(k[1:])) == 1 and h != meta[t]["clean"][int(k[1])]:
            raise ValueError("Endpoint " + k)
        if not pilot:
            if syn.note(DEST / r["uid"] / (armname(k) + ".wav"), y) != h:
                raise ValueError("Unexpected signal")
        result[k] = dict(sha256=h, frames=len(y), clock=t, command=info)
    clean()
    return dict(clocks=meta, conditions=result)


def batch(job):
    seq, h = job
    who = None
    refs, _ = registered()
    for i, r in enumerate(seq, 1):
        p = DEST / r["uid"] / "record.json"
        if not p.exists():
            if who is None:
                who = speakers_pair()
            doc = run_case(who, r, refs)
            st.save(p, dict(version=h, row=r, **doc))
        print("Completed", r["uid"], i, len(seq), flush=True)
    return len(seq)


def finalize(h):
    refs, seq = registered()
    panel = []
    cases = {}
    meta = {}
    for r in seq:
        uid = r["uid"]
        folder = DEST / uid
        p = folder / "record.json"
        d = st.read(p)
        if d["version"] != h or d["row"] != r or set(d["conditions"]) != set((*ARMS, *SHIFT)):
            raise ValueError("Changed row")
        cases[uid] = st.sha(p)
        meta[uid] = d["clocks"]
        for k, v in d["conditions"].items():
            t = v["clock"]
            if t != (int(k[0]) if k in ARMS else SHIFT.index(k)):
                raise ValueError("Wrong clock")
            if k in (OLD, NEW) and v["sha256"] != refs[uid, t, "read"]["sha256"]:
                raise ValueError("Unmatched previous stage")
            if k in SHIFT:
                if (
                    abs(
                        v["command"]["median"]
                        - d["conditions"][(NEW, OLD)[t]]["command"]["median"]
                    )
                    > 1e-5
                ):
                    raise ValueError("Mismatched register")
            q = reg.take(
                NAME,
                "welt",
                r["corpus"],
                uid,
                armname(k),
                r["text"],
                folder / (armname(k) + ".wav"),
                v["sha256"],
                seed=r["seed"],
                cell=k,
                clock=t,
                voiced=d["clocks"][t]["voiced"],
                command=v["command"]["median"],
                guarded=v["command"]["guarded"],
                offset=v["command"]["shift_st"],
            )
            if q["frames"] != v["frames"] or q["frames"] != d["clocks"][t]["frames"]:
                raise ValueError("Different length")
            panel.append(q)
    unique = {r["sha256"] for r in panel}
    if (
        len(panel) != 748
        or len({r["id"] for r in panel}) != len(panel)
        or tag() != h
        or unique & {r["sha256"] for r in st.read(reg.REFS)}
    ):
        raise ValueError("Incomplete or changing materials")
    st.save(
        FILE,
        dict(
            version=h, records=cases, clocks=meta, axes=AXES, rows=panel, anchors=st.sha(reg.REFS)
        ),
    )
    print("Complete", len(panel), "unique", len(unique), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=("record", "run", "verify", "acoustics"))
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    clean()
    h = tag(a.task == "record")
    if a.task == "record":
        print(h)
        return
    if a.task == "run":
        _, cases = registered()
        n = max(1, min(a.workers, len(cases)))
        if sum(stream(batch, [(cases[j::n], h) for j in range(n)], a.workers)) != len(cases):
            raise ValueError("Incomplete jobs")
    elif not FILE.exists():
        raise FileNotFoundError(FILE)
    finalize(h)
    if a.task == "acoustics":
        scores = dict(stream(acoustic.point, acoustic.samples(st.read(FILE)["rows"]), a.workers))
        st.save(
            st.DOCS / (NAME + "-acoustics.json"),
            dict(source=st.sha(FILE), code=st.sha(st.HERE / "acoustic.py"), signals=scores),
        )
        print("Acoustic observations", len(scores), flush=True)


if __name__ == "__main__":
    main()
