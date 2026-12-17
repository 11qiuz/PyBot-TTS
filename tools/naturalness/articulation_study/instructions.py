"""W73a. Distinguish lexical selection, local pitch instruction and articulation on stage."""

from __future__ import annotations
import argparse
import json
from dataclasses import replace
import numpy as np
from ..c0_dynamics.control import clean, HOP, stream
from ..c0_dynamics.public import pcm_hash
from ..c0_dynamics.corpus import read, fingerprint, save
from ..source_study import local, ear
from ..phrase_study import lexical, stage
from ..harmonic_study import examples as ex
from . import study as st, speak, cards

NAME = "instructions"
INDEX = st.DOCS / (NAME + ".json")
DEPS = (*cards.DEPS, NAME, "spell", "reading", "speak", "wordclock")
CUT = tuple("x_" + str(j) + "_3" for j in (1, 2, 5, 6))
SCENES = {
    "test": "[松口气]雨停了。[停顿 250ms][抽气 235ms][停顿 135ms][认真]你看，[停顿 210ms][字长 225ms]**天**边亮了。",
    "day": "[松口气]雨真的停了。[停顿 420ms][轻柔]你看，[停顿 210ms][字长 225ms]**天**边亮起来了。",
    "train": "[轻柔]别担心，[停顿 290ms]明天一早我来接你。",
    "birds": "[认真]她抬起头，[停顿 315ms]看见一群鸟飞向天际。",
    "mail": "[认真]等一下，[停顿 215ms]你把邮票**贴**反了。",
    "hand": "[认真]把[字调 3][字长 265ms]**手**给我，[停顿 305ms]我们从这[字调 1][字长 240ms]**边**过去。",
    "bank": "银行的[读音 hang2]行，行走的[读音 xing2]行。",
}
ACTIVE = speak.Diction("follow", release=1.0)
SCRIPTS = (*CUT, *SCENES)


def tag(record=False):
    if cards.tag() != read(cards.INDEX)["version"]:
        raise ValueError("Cards changed")
    return st.lock(NAME, DEPS, record, (cards.INDEX, local.SOURCE, ear.LIB))


def enroll(sp):
    if sp != "welt" and read(local.SOURCE) != local.metadata(local.ROOT):
        raise ValueError("Reference drift")
    return speak.Actor(() if sp == "welt" else (local.source(sp),))


def timing(d):
    return dict(
        units=[[q[k] for k in ("start", "rime", "end")] for q in d["units"]],
        rests=[[r[k] for k in ("after", "start", "stop", "requested")] for r in d["rests"]],
        events=[[e[k] for k in ("after", "start", "end")] for e in d["events"]],
    )


def slope(q, k, hz):
    f = ear.pitch(q.audio, len(q.audio) // HOP, hz)
    u = q.receipt["units"][k]
    a, b = (int(round(u[z] / HOP)) for z in ("rime", "end"))
    x = f[a:b]
    v = x[x > 0]
    if len(v) < 5:
        return None
    w = max(1, int(round(len(v) * 0.22)))
    return float(12 * np.log2(np.median(v[-w:]) / np.median(v[:w])))


def sound(a, p, person, changes, **kwargs):
    rate = person.resonance if p.cues else None
    q = speak.perform(
        a, p, identity=person.identity, resonance=rate, changes=changes, strict=True, **kwargs
    )
    if pcm_hash(q.audio) != q.receipt["sha256"]:
        raise ValueError("Inconsistent audio")
    for event in q.receipt["rests"]:
        if event["requested_ms"] != event["milliseconds"]:
            raise ValueError("Pause drift")
    return q


def try_scene(person, u):
    text = SCENES[u]
    p, marks = speak.compile_line(text)
    base, changes = person.prepare(p, marks, st.SEED)
    q = {}
    err = None
    legacy = None
    try:
        legacy = stage.from_plan(
            base.plan,
            p,
            identity=person.identity,
            clock="fixed",
            strict=True,
            resonance=person.resonance if p.cues else None,
        )
    except ValueError as exc:
        if not p.lengths or "固定部分" not in str(exc):
            raise
        err = str(exc)
    if legacy:
        old = sound(base, p, person, changes)
        if not np.array_equal(legacy.audio, old.audio) or timing(legacy.receipt) != timing(
            old.receipt
        ):
            raise ValueError("Disabled W73 changed W68")
    for k, setting in (("base", speak.Diction()), ("edit", ACTIVE)):
        q[k] = sound(base, p, person, changes, word_clock="onset", diction=setting)
    if timing(q["base"].receipt) != timing(q["edit"].receipt):
        raise ValueError("Loss of script timing")
    return q, err


def qie(person, sp, u):
    ref = read(cards.INDEX)["cases"][st.key(sp, u)]
    text, seed = ref["text"], ref["seed"]
    k = ref["index"]
    p, marks = speak.compile_line(text)
    a, no = person.prepare(p, marks, seed)
    if pcm_hash(ex.render(a.current.src)) != ref["pcm"]:
        raise ValueError("Reading leaked")
    first = sound(a, p, person, no)
    tone = sound(a, replace(p, tones=(lexical.Mark(k + 1, 1),)), person, no)
    p1, marks = speak.compile_line(text.replace("切", "[读音 qie1]切"))
    b, changes = person.prepare(p1, marks, seed)
    selected = sound(b, p1, person, changes)
    if b.plan.words[k]["pinyin"] != "qie1" or tone.receipt["units"][k]["pronunciation"] != "qie1":
        raise ValueError("Explicit tone not applied")
    if timing(first.receipt) != timing(tone.receipt):
        raise ValueError("Tone changed clock")
    data = dict(
        before=a.plan.words[k]["pinyin"],
        index=k,
        units=[a.plan.words[k]["head"], b.plan.words[k]["head"]],
        changed=[
            i + 1
            for i, (x, y) in enumerate(zip(a.plan.words, b.plan.words, strict=True))
            if (x["head"], x["tail"]) != (y["head"], y["tail"])
        ],
        slopes={
            j: slope(q, k, a.center)
            for j, q in (("base", first), ("pitch", tone), ("lexical", selected))
        },
    )
    return dict(base=first, pitch=tone, lexical=selected), data


def file(sp, u):
    return st.CACHE / NAME / (st.key(sp, u) + ".json")


def test(person, sp, u):
    if u in CUT:
        q, info = qie(person, sp, u)
    else:
        try:
            q, err = try_scene(person, u)
        except ValueError as exc:
            if "固定部分" not in str(exc):
                raise
            return dict(pcm={}, receipts={}, info=dict(rejected=str(exc)))
        info = dict(legacy_error=err)
    return dict(
        pcm={k: v.receipt["sha256"] for k, v in q.items()},
        receipts={k: v.receipt for k, v in q.items()},
        info=info,
    )


def batch(job):
    sp, token, action = job
    person = None
    data = []
    for u in SCRIPTS:
        p = file(sp, u)
        if action == "live" or (not p.exists() and action == "run"):
            if person is None:
                person = enroll(sp)
            z = dict(version=token, sp=sp, uid=u, **test(person, sp, u))
            if action == "run" and not p.exists():
                save(p, z)
            if json.loads(json.dumps(z, allow_nan=False)) != read(p):
                raise ValueError("Changed data " + str(p))
        d = read(p)
        if d["version"] != token or d["sp"] != sp or d["uid"] != u:
            raise ValueError("Old receipt")
        print(sp, u, d["info"].get("rejected", "OK"), flush=True)
        data.append(d)
        clean()
    return data


def summarize(data):
    x = [d for d in data if d["uid"] in CUT]
    scenes = [d for d in data if d["uid"] in SCENES]
    ready = [d for d in scenes if d["pcm"]]
    return dict(
        clips=sum(len(d["pcm"]) for d in data),
        old_tone4=sum(d["info"]["before"] == "qie4" for d in x),
        changed=sum(bool(d["info"]["changed"]) for d in x),
        new_timing=sum(
            timing(d["receipts"]["base"]) != timing(d["receipts"]["lexical"]) for d in x
        ),
        timings=len(ready),
        legacy=sum(d["info"]["legacy_error"] is None for d in ready),
        rejected=[st.key(d["sp"], d["uid"]) for d in scenes if not d["pcm"]],
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=("record", "run", "report", "verify", "live"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    h = tag(a.task == "record")
    print(h, flush=True)
    if a.task in ("run", "report", "live"):
        if a.task != "run" and not INDEX.exists():
            raise FileNotFoundError(INDEX)
        data = [
            d
            for batch_data in stream(batch, [(s, h, a.task) for s in st.SP], a.workers)
            for d in batch_data
        ]
        cases = {st.key(d["sp"], d["uid"]): fingerprint(file(d["sp"], d["uid"])) for d in data}
        pcm = {st.key(d["sp"], d["uid"]): d["pcm"] for d in data}
        q = summarize(data)
        st.preserve(INDEX, dict(version=h, cases=cases, pcm=pcm, summary=q))
        print(q)


if __name__ == "__main__":
    main()
