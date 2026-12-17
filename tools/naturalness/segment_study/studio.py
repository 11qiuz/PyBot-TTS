"""W79c. Real text entrances, receipts, previous engine, controlled pauses and exact listening outputs."""

from __future__ import annotations
import argparse
import json
import numpy as np
from ..articulation_study import instructions as prior
from ..c0_dynamics.corpus import read, save, fingerprint
from ..c0_dynamics.control import stream, clean
from ..c0_dynamics.public import pcm_hash
from ..source_study import local, ear
from ..register_study import playlist
from . import study as st, material as ma, transcribe as ts, direct, speak

NAME = "studio"
INDEX = st.DOCS / (NAME + "-audio.json")
DEPS = (*ts.DEPS, "speak", "direct", NAME)
SCENES = {
    "rain": "[松口气]雨停了。[停顿 420ms][轻柔]你听，[停顿 220ms]天台上还有人在唱歌。",
    "day": "[轻柔]别怕，[停顿 300ms][认真]等天亮了，[停顿 210ms]我来接你。",
    "home": "[认真]再等一会儿。[停顿 380ms][轻柔]等天亮了，[停顿 265ms]我们就回家。",
    "sky": "[认真]手给我，[停顿 260ms]我们从这边走。[停顿 360ms][轻柔]你看，[停顿 165ms]天要亮了。",
    "tone": "下一个字是[字调 2]天。",
    "test": prior.SCENES["test"],
    "timed": "[轻柔]你看，[停顿 245ms][字长 245ms]天快亮了。",
    "heat": "[认真]你听，[停顿 350ms]雨已经停了。[停顿 450ms][轻柔]再过一会儿，[停顿 280ms]我们就能看见星星了。",
    "close": "[松口气]雨停了。[停顿 225ms][轻柔]你听，[停顿 410ms]天台上还有人在唱歌。",
}
NAMES = {"welt": "132-Stage", "huo": "133-Stage", "zhuang": "134-Stage"}


def tag(record=False):
    if any(speak.PRESETS[k] != ts.frozen.ARMS[k] for k in ("read", "basic", "core")):
        raise ValueError("Presets changed")
    if read(ts.INDEX)["version"] != ts.tag():
        raise ValueError("Audition changed")
    return st.lock(NAME, DEPS, record, (ma.INDEX, ts.INDEX, local.SOURCE, prior.INDEX, ear.LIB))


def direct_tests(person, sp, source, name):
    m = next(d for d in source["files"] if d["file"] == name + ".wav")
    out = []
    for r, f in zip(source["answers"][name], m["takes"], strict=True):
        u = r["code"]
        x = ma.CASES[u]
        k = x["index"]
        text = x["text"]
        if x.get("pin"):
            text = text.replace(x["letter"], "[读音 " + x["expected"] + "]" + x["letter"])
        q = person.speak(
            text,
            diction=speak.preset("read", [k + 1]),
            seed=x["seed"],
            factor=1.36 if r["arm"] == "long" else 1.0,
        )
        if (
            f["label"] != u
            or f["input_sha256"] != pcm_hash(q.audio)
            or q.receipt["sha256"] != f["input_sha256"]
        ):
            raise ValueError("Direct reading changed")
        unit = q.receipt["units"][k]
        if [unit[a] for a in ("start", "rime", "end")] != [i * 120 for i in r["span"]]:
            raise ValueError("Wrong intervention time")
        out.append(q.receipt)
    return dict(receipts=out, pcm=[d["sha256"] for d in out])


def scene(person, key):
    p, o = speak.compile_line(SCENES[key])
    plan, changes = person.prepare(p, o, st.SEED)
    opts = dict(
        identity=person.identity,
        changes=changes,
        resonance=person.resonance if p.cues else None,
        word_clock="onset",
        strict=True,
    )
    old = speak.previous.perform(plan, p, **opts)
    before = speak.perform(plan, p, **opts)
    after = speak.perform(plan, p, diction=speak.preset("read"), **opts)
    if not np.array_equal(old.audio, before.audio):
        raise ValueError("Old output changed")
    for q in (old, before, after):
        if pcm_hash(q.audio) != q.receipt["sha256"]:
            raise ValueError("Media mismatch")
        if prior.timing(q.receipt) != prior.timing(old.receipt):
            raise ValueError("Clock changed")
        if any(e["requested_ms"] != e["milliseconds"] for e in q.receipt["rests"]):
            raise ValueError("Pause changed")
    log = after.receipt["articulation"]
    if key == "tone":
        if (
            log["lift"]
            or log["tone_priority"] != [6]
            or after.receipt["units"][5]["pronunciation"] != "tian2"
        ):
            raise ValueError("Lost explicit tone")
    if key == "heat" and not np.array_equal(before.audio, after.audio):
        raise ValueError("No target should be an exact no-op")
    if key == "timed":
        w = after.receipt["units"][2]
        if w["end"] - w["start"] != 245 * 24:
            raise ValueError("Explicit duration")
    return (
        dict(
            receipts=[q.receipt for q in (before, after)],
            pcm=[pcm_hash(q.audio) for q in (old, before, after)],
        ),
        after.audio,
    )


def path(sp, u):
    return st.CACHE / NAME / (st.key(sp, u) + ".json")


def work(job):
    sp, token, action = job
    bank = read(ts.INDEX)
    if sp != "welt" and read(local.SOURCE) != local.metadata(local.ROOT):
        raise ValueError("Voice reference mismatch")
    person = None
    files = {}
    audio = {}
    keys = [r["file"][:-4] for r in bank["files"] if r["sp"] == sp]
    ids = [("rec_" + r.replace("-", "_"), r) for r in keys] + [(k, k) for k in SCENES]
    for u, name in ids:
        p = path(sp, u)
        if action == "live" or (action == "run" and (not p.exists() or name in ("rain", "day"))):
            if person is None:
                person = direct.Actor(() if sp == "welt" else (local.source(sp),))
            if name in SCENES:
                data, y = scene(person, name)
                if name in ("rain", "day"):
                    audio[name] = y
            else:
                data = direct_tests(person, sp, bank, name)
            savefile = dict(version=token, uid=u, sp=sp, **data)
            if not p.exists() and action == "run":
                save(p, savefile)
            if json.loads(json.dumps(savefile, allow_nan=False)) != read(p):
                raise ValueError("Receipt drift " + u)
        if read(p)["version"] != token:
            raise ValueError("Unknown receipt " + u)
        files[st.key(sp, u)] = fingerprint(p)
        print(sp, u, flush=True)
        clean()
    if action == "report":
        published = next(v for v in read(INDEX)["files"] if v["sp"] == sp)
        playlist.check(st.DEST, published)
    else:
        published = playlist.publish(
            st.DEST,
            NAMES[sp],
            ["rain", "day"],
            [audio["rain"], audio["day"]],
            sp=sp,
            uid="studio",
            text=SCENES["rain"] + " / " + SCENES["day"],
            only_check=action == "live",
        )
    return files, published


def summary(cases):
    pcm = {k: read(st.CACHE / NAME / (k + ".json"))["pcm"] for k in cases}
    durations = {}
    clocks = changed = 0
    for key in SCENES:
        same = []
        for s in st.SP:
            x, y = read(path(s, key))["receipts"]
            if prior.timing(x) != prior.timing(y):
                raise ValueError("Timestamp drift")
            same.append([e["milliseconds"] for e in y["rests"]])
            clocks += 1
            changed += int(x["sha256"] != y["sha256"])
        if same[0] != same[1] or same[1] != same[2]:
            raise ValueError("Voice-dependent pause")
        durations[key] = same[0]
    if durations["rain"] == durations["close"]:
        raise ValueError("Pause ignored")
    clips = sum(len(v) for k, v in pcm.items() if k.split("_", 1)[1] not in SCENES)
    return dict(
        pcm=pcm, summary=dict(direct=clips, clocks=clocks, changed=changed, durations=durations)
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=("record", "verify", "run", "live", "report"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    h = tag(a.task == "record")
    print(h, flush=True)
    if a.task in ("run", "report", "live"):
        if a.task != "run" and not INDEX.exists():
            raise FileNotFoundError(INDEX)
        data = list(stream(work, [(s, h, a.task) for s in st.SP], a.workers))
        cases = {k: v for files, _ in data for k, v in files.items()}
        q = summary(cases)
        st.preserve(INDEX, dict(version=h, cases=cases, files=[m for _, m in data], **q))
        print(q["summary"])


if __name__ == "__main__":
    main()
