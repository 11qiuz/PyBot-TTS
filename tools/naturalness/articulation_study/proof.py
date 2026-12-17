"""W73b. Listen after checking the full script through an independent clock."""

from __future__ import annotations

import argparse
import json
import numpy as np
from ..c0_dynamics.control import stream, clean
from ..c0_dynamics.corpus import read, fingerprint
from ..c0_dynamics.public import pcm_hash
from ..phrase_study.lexical import Mark
from ..register_study import playlist
from ..source_study import pauses
from . import study as st, instructions as ins, cards, speak

NAME = "proof"
INDEX = st.DOCS / (NAME + "-audio.json")
DEPS = (*ins.DEPS, NAME)
VOICES = ("welt", "huo", "zhuang")
PANELS = (("122-Day", "day"), ("123-Hand", "hand"))
CUT = "x_2_3"
ORDER = ("pitch", "base", "joint", "lexical")
DB = (-46, -42, -38)


def tag(record=False):
    if ins.tag() != read(ins.INDEX)["version"]:
        raise ValueError("Instruction drift")
    return st.lock(NAME, DEPS, record, (ins.INDEX, cards.INDEX))


def check(sp, uid, q):
    key = st.key(sp, uid)
    p = ins.file(sp, uid)
    if read(ins.INDEX)["cases"][key] != fingerprint(p):
        raise ValueError("Changed W73a cache")
    d = read(p)
    if set(q) != set(d["pcm"]):
        raise ValueError("Missing arm")
    for label, r in q.items():
        if (
            pcm_hash(r.audio) != d["pcm"][label]
            or json.loads(json.dumps(r.receipt, allow_nan=False)) != d["receipts"][label]
        ):
            raise ValueError("W73a mismatch " + key + "/" + label)


def readout(q, center, uid):
    doc = q.receipt
    y = q.audio
    gaps = []
    for g in doc["rests"]:
        spans = g.get("quiet", [[g["start"], g["stop"]]])
        if sum(b - a for a, b in spans) != g["requested"]:
            raise ValueError("Changed rest")
        for a, b in spans:
            gap = dict(
                unit=g["after"],
                want=(b - a) / 24,
                **{str(t): pauses.measure(y, (a + b) / 2, t) for t in DB},
            )
            gaps.append(gap)
    events = []
    for e in doc["events"]:
        a, b = e["start"], e["end"]
        if b - a != 24 * e["ms"] or pcm_hash(y[a:b]) != e["sha256"]:
            raise ValueError("Incorrect event")
        events.append(e["ms"])
    if uid == "test" and (events != [235] or [r["want"] for r in gaps] != [250, 135, 210]):
        raise ValueError("Independent time budgets changed")
    marks = {}
    lengths = {"test": {"天": 225}, "day": {"天": 225}, "hand": {"手": 265, "边": 240}}.get(
        uid, {}
    )
    for k, u in enumerate(doc["units"]):
        ch = u["char"]
        if ch in lengths:
            n = (u["end"] - u["start"]) / 24
            if n != lengths[ch]:
                raise ValueError("Changed duration " + ch)
            marks[ch] = dict(duration=n, slope=ins.slope(q, k, center))
    if set(marks) != set(lengths):
        raise ValueError("Missing target")
    return dict(gaps=gaps, marks=marks, events=events, peak=float(np.max(abs(y))))


def batch(sp):
    person = ins.enroll(sp)
    records = {}
    clips = {}
    for uid in ins.SCRIPTS:
        if uid in ins.CUT:
            q, info = ins.qie(person, sp, uid)
            check(sp, uid, q)
            ref = read(cards.INDEX)["cases"][st.key(sp, uid)]
            k = ref["index"]
            p, marks = speak.compile_line(ref["text"].replace("切", "[读音 qie1]切"))
            plan, changes = person.prepare(p, marks, ref["seed"])
            joint = ins.sound(plan, p, person, changes, marks=(Mark(k + 1, 1),))
            if ins.timing(q["lexical"].receipt) != ins.timing(joint.receipt):
                raise ValueError("Pitch changed selection clock")
            if [r["unit"] for r in joint.receipt["edits"] if r["applied"]] != [k + 1]:
                raise ValueError("Target missed")
            q["joint"] = joint
            info["slopes"]["joint"] = ins.slope(joint, k, plan.center)
            info["joint"] = joint.receipt
            records[uid] = info
            if uid == CUT and sp == "welt":
                clips[uid] = {label: r.audio for label, r in q.items()}
        else:
            q, _ = ins.try_scene(person, uid)
            check(sp, uid, q)
            p, marks = speak.compile_line(ins.SCENES[uid])
            plan, _ = person.prepare(p, marks, st.SEED)
            records[uid] = {a: readout(v, plan.center, uid) for a, v in q.items()}
            if uid in dict(PANELS).values():
                clips[uid] = q["edit"].audio
        print(sp, uid, flush=True)
        clean()
    return sp, records, clips


def summary(records):
    cuts = [r[uid] for r in records.values() for uid in ins.CUT if r[uid]["before"] == "qie4"]
    slopes = {k: np.array([abs(r["slopes"][k]) for r in cuts]) for k in ORDER}
    data = dict(
        n=len(cuts),
        improved=int(sum(slopes["joint"] < slopes["lexical"])),
        median={k: float(np.median(s)) for k, s in slopes.items()},
    )
    clocks = {}
    for a in ("base", "edit"):
        rows = [g for d in records.values() for uid in ins.SCENES for g in d[uid][a]["gaps"]]
        clocks[a] = {}
        for t in DB:
            errors = [abs(g[str(t)] - g["want"]) for g in rows]
            clocks[a][str(t)] = dict(
                n=len(errors), mean=float(np.mean(errors)), maximum=max(errors)
            )
    return dict(selection=data, clock=clocks)


def publish(clips, only_check):
    for name, u in PANELS:
        p, _ = speak.compile_line(ins.SCENES[u])
        yield playlist.publish(
            st.DEST,
            name,
            VOICES,
            [clips[s][u] for s in VOICES],
            uid=u,
            sp="multi",
            text=p.speech.text,
            only_check=only_check,
        )
    yield playlist.publish(
        st.DEST,
        "124-Cut",
        ORDER,
        [clips["welt"][CUT][a] for a in ORDER],
        uid=CUT,
        sp="welt",
        text=cards.CASES[CUT]["text"],
        only_check=only_check,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=("run", "report", "record", "verify"))
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    token = tag(args.task == "record")
    print(token, flush=True)
    if args.task in ("run", "report"):
        if args.task == "report" and not INDEX.exists():
            raise FileNotFoundError(INDEX)
        records, clips = {}, {}
        for sp, data, waves in stream(batch, VOICES, args.workers):
            records[sp] = data
            clips[sp] = waves
        stats = summary(records)
        print(stats, flush=True)
        files = list(publish(clips, args.task == "report"))
        st.preserve(INDEX, dict(version=token, files=files, summary=stats, records=records))


if __name__ == "__main__":
    main()
