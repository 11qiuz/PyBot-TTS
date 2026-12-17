"""SV5: fixed presentation at two register levels for an existing pair of performances."""

from __future__ import annotations
import argparse
from dataclasses import replace
from unittest.mock import patch
import numpy as np

from ..c0_dynamics.control import stream, validate, clean
from ..c0_dynamics.public import pcm_hash
from ..source_study import ear
from ..phrase_study import actor
from . import synthesis as syn, study as st, registry as reg, acoustic

NAME = "crossing"
INDEX = st.DOCS / (NAME + ".json")
DEST = st.CACHE / NAME
DIFFERENT = ("call", "urgent")
ORIGINAL = ("stage", *DIFFERENT)
SUFFIX = ("raised", "lowered")
CELLS = (*ORIGINAL, *(a + "_" + k for a in DIFFERENT for k in SUFFIX))


def tag(record=False):
    if syn.tag() != st.read(st.DOCS / "synthesis.json")["version"]:
        raise ValueError("Baseline drift")
    return st.lock(
        NAME,
        [st.HERE / (k + ".py") for k in ("synthesis", "registry", "acoustic", NAME)]
        + [
            reg.path("main"),
            st.DOCS / "synthesis.json",
            st.DOCS / "synthesis-lock.json",
            st.DOCS / "judge-lock.json",
            reg.REFS,
            ear.LIB,
        ],
        record,
    )


def commands(src):
    c = src.control
    v = c.f0_hz[c.voiced]
    return dict(
        voiced=int(len(v)), median=float(np.median(v)), low=float(v.min()), high=float(v.max())
    )


def shift(src, goal):
    x = src.control
    c = x.copy()
    voiced = x.voiced
    of = x.f0_hz[voiced]
    ratio = float(goal / np.median(of))
    proposed = of * ratio
    new = np.clip(proposed, np.minimum(56.0, of), np.maximum(700.0, of))
    c.f0_hz[voiced] = new
    power = syn.mixture.power(src)
    changed = syn.legato.power(replace(src, control=validate(c)), power)
    if not np.allclose(syn.mixture.power(changed), power, atol=1.0e-15, rtol=1.0e-8):
        raise ValueError("Changed expected power")
    info = commands(changed)
    if (
        abs(info["median"] - goal) > 1.0e-5
        or not np.array_equal(c.voiced, voiced)
        or info["low"] <= 55.0
    ):
        raise ValueError("Register mismatch")
    info.update(guarded=int((new != proposed).sum()), shift_st=float(12 * np.log2(ratio)))
    return changed, info


def capture(who, plan, script, goal=None):
    emitter = actor.emit
    calls = []

    def emit(s, t, strict):
        if calls:
            calls.append("clock")
            return emitter(s, t, strict)
        before = commands(t.item.src)
        if goal is not None:
            src, info = shift(t.item.src, goal)
            t = replace(t, item=replace(t.item, src=src))
        else:
            info = dict(**before, shift_st=0.0, guarded=0)
        calls.append(dict(before=before, after=info))
        return emitter(s, t, strict)

    with patch.object(actor, "emit", emit):
        result = syn.act(who, plan, script)
    if (
        len(calls) != 2
        or calls[-1] != "clock"
        or pcm_hash(result.audio) != result.receipt["sha256"]
    ):
        raise ValueError("Ambiguous clock")
    return result, calls[0]


def clock(z):
    d = z.receipt
    return st.token(
        dict(
            n=len(z.audio),
            seed=d["seed"],
            text=d["text"],
            voice=d["voice"],
            units=[(x["char"], x["start"], x["rime"], x["end"]) for x in d["units"]],
            rests=[(x["after"], x["start"], x["stop"], x["requested"]) for x in d["rests"]],
        )
    )


def spot(anchors, sp, uid, arm):
    return anchors[sp, uid, arm]


def location(sp, uid):
    if sp not in st.SP or not uid.isidentifier():
        raise ValueError("Unexpected prompt")
    return DEST / sp / uid


def measure(who, sp, row, anchors, *, pilot=False):
    uid = row["uid"]
    text = row["text"]
    plan, _ = syn.compile_once(who, sp, text, row["seed"])
    scripts = {k: ("[" + syn.TAGS[k] + "]" if k != "stage" else "") + text for k in ORIGINAL}
    found = {}
    for arm in CELLS:
        if arm in ORIGINAL:
            base = arm
            goal = None
        else:
            kind, operation = arm.split("_")
            base, other = ("stage", kind) if operation == "raised" else (kind, "stage")
            goal = found[other]["after"]["median"]
        z, info = capture(who, plan, scripts[base], goal)
        h = z.receipt["sha256"]
        item = dict(sha256=h, frames=len(z.audio), clock=clock(z), source=base, **info)
        if arm in ORIGINAL:
            anchor = spot(anchors, sp, uid, base)
            if (
                h != anchor["sha256"]
                or item["frames"] != anchor["frames"]
                or anchor["seed"] != row["seed"]
            ):
                raise ValueError("SV1 reproduction failed")
        else:
            if item["clock"] != found[base]["clock"] or item["before"] != found[base]["before"]:
                raise ValueError("Time or baseline changed")
            if not pilot:
                path = location(sp, uid) / (arm + ".wav")
                if syn.note(path, z.audio) != h:
                    raise ValueError("Media mismatch")
        found[arm] = item
        clean()
    return found


def registered():
    real = st.read(reg.path("main"))["rows"]
    anchors = {
        (r["sp"], r["uid"], r["arm"]): r
        for r in real
        if r["target"] in st.SP and r["corpus"] in syn.FOCUS and r["arm"] in ORIGINAL
    }
    cases = [r for r in syn.prompts() if r["corpus"] in syn.FOCUS]
    if len(cases) != 22 or len(anchors) != 198:
        raise ValueError("Unexpected SV1 coverage")
    return anchors, cases


def worker(job):
    sp, part, h = job
    who = None
    anchors, _ = registered()
    for i, row in enumerate(part):
        p = location(sp, row["uid"]) / "record.json"
        if not p.exists():
            if who is None:
                who = syn.enroll(sp)
            d = measure(who, sp, row, anchors)
            st.save(p, dict(version=h, voice=sp, text=row, conditions=d))
        if (i + 1) % 4 == 0 or i == len(part) - 1:
            print(sp, i + 1, len(part), flush=True)
    return len(part)


def material(sp, row, arm, d, anchors):
    if arm in ORIGINAL:
        q = spot(anchors, sp, row["uid"], arm)
        p = reg.verify(q)
        if st.sha(p) != d["sha256"]:
            raise ValueError("Changed base")
    else:
        p = location(sp, row["uid"]) / (arm + ".wav")
    if d["source"] not in ORIGINAL:
        raise ValueError("Changed source")
    entry = reg.take(
        NAME,
        sp,
        row["corpus"],
        row["uid"],
        arm,
        row["text"],
        p,
        d["sha256"],
        seed=row["seed"],
        command=d["after"]["median"],
        guarded=d["after"]["guarded"],
        offset=d["after"]["shift_st"],
        active=d["after"]["voiced"],
        clock=d["clock"],
    )
    if entry["frames"] != d["frames"]:
        raise ValueError("Changed length")
    return entry


def finalize(h):
    anchors, rows = registered()
    cases = {}
    panel = []
    for sp in st.SP:
        for r in rows:
            uid = r["uid"]
            p = location(sp, uid) / "record.json"
            doc = st.read(p)
            if (doc["version"], doc["voice"], doc["text"]) != (h, sp, r) or set(
                doc["conditions"]
            ) != set(CELLS):
                raise ValueError("Incomplete crossing")
            cases[sp + "_" + uid] = st.sha(p)
            for arm in CELLS:
                d = doc["conditions"][arm]
                if d["clock"] != doc["conditions"][d["source"]]["clock"]:
                    raise ValueError("Lost timing")
                panel.append(material(sp, r, arm, d, anchors))
    if len(panel) != 462 or len({r["id"] for r in panel}) != 462:
        raise ValueError("Missing audio")
    if {r["sha256"] for r in panel} & {v["sha256"] for v in st.read(reg.REFS)}:
        raise ValueError("Replay")
    st.save(INDEX, dict(version=h, records=cases, rows=panel, anchors=st.sha(reg.REFS)))
    print("Complete", len(panel), "unique", len(set(r["sha256"] for r in panel)), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=("record", "run", "verify", "acoustics"))
    p.add_argument("--workers", type=int, default=3)
    args = p.parse_args()
    h = tag(args.task == "record")
    if args.task == "record":
        print(h)
        return
    if args.task == "run":
        _, rows = registered()
        n = max(1, args.workers // 3)
        jobs = [(s, rows[j::n], h) for j in range(n) for s in st.SP]
        if sum(stream(worker, jobs, args.workers)) != 66:
            raise ValueError("Incomplete workload")
    if args.task != "run" and not INDEX.exists():
        raise FileNotFoundError(INDEX)
    finalize(h)
    if args.task == "acoustics":
        work = acoustic.samples(st.read(INDEX)["rows"])
        scores = dict(stream(acoustic.point, work, args.workers))
        st.save(
            st.DOCS / "crossing-acoustics.json",
            dict(source=st.sha(INDEX), code=st.sha(st.HERE / "acoustic.py"), signals=scores),
        )
        print("Acoustic checks", len(scores), flush=True)


if __name__ == "__main__":
    main()
