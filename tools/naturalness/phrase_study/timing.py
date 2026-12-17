"""W68b. Speech and cue independence on a common sample clock."""

from __future__ import annotations
from functools import partial
import numpy as np
from ..c0_dynamics.corpus import read
from ..c0_dynamics.public import pcm_hash
from ..source_study import pauses
from . import (
    actor,
    breathing,
    corpus,
    cues,
    drama,
    panel,
    player,
    readback,
    respire,
    stage,
    study as st,
    timeline,
)

NAME = "timing"
MODULES = (*breathing.MODULES, "cues", "stage", "timeline", NAME)
SCRIPTS = {
    **drama.SCRIPTS,
    "letter": "[轻声]这封信，[停顿 465ms][含泪]你还[字长 245ms]**留**着啊。",
    "relief": "[低落]医生说，[停顿 480ms][松口气]我可以[时长 515ms]回家[/时长]了。",
    "birthday": "[欣喜]生日快乐！[停顿 475ms][含笑]许个愿吧。",
    "nightfall": "[轻声]天快黑了。[停顿 455ms][试探]我们一起回去吧。",
    "old_hand": "[轻柔]你把[字调 3][字长 265ms]**手**给我。",
    "old_path": "[提醒，轻声]我们从这[字调 1][字长 240ms]**边**走吧。",
}
CASES = tuple((sp, k) for sp in st.SP for k in SCRIPTS)
EVENTS = {
    "home": ("[停顿 360ms]", "[停顿 230ms][抽气 235ms 0.82][停顿 130ms]"),
    "returning": ("[停顿 400ms]", "[停顿 280ms][抽气 300ms 0.88][停顿 120ms]"),
    "alone": ("[停顿 340ms]", "[停顿 195ms][抽气 335ms 0.73][停顿 145ms]"),
    "rain": ("[停顿 580ms]", "[停顿 265ms][抽泣 715ms 0.79][停顿 315ms]"),
    "relief": ("[停顿 480ms]", "[停顿 180ms][叹气 620ms 0.79][停顿 300ms]"),
    "letter": ("[停顿 465ms]", "[停顿 225ms][吸气 300ms][停顿 240ms]"),
    "birthday": ("[停顿 475ms]", "[停顿 135ms][轻笑 410ms 0.63][停顿 340ms]"),
    "night": ("[停顿 385ms]", "[停顿 170ms][呼气 345ms][停顿 215ms]"),
    "back": ("[停顿 235ms]", "[停顿 120ms][换气 185ms 1.19][停顿 115ms]"),
    "nightfall": ("[停顿 455ms]", "[停顿 165ms][吸气 175ms][停顿 110ms][抽气 225ms][停顿 180ms]"),
    "old_hand": ("你把", "[吸气 250ms 0.65][停顿 75ms]你把"),
    "old_path": ("走吧。", "走吧。[呼气 375ms 0.7]"),
}
MODES = ("old", "air", "flow")
VOICE = player.Voice(1.16, core="global")


def tag(record=False):
    breathing.tag()
    return st.lock(
        NAME,
        MODULES,
        record,
        (
            *corpus.inputs(),
            st.DOCS / (readback.NAME + ".json"),
            breathing.INDEX,
            *(breathing.file(v) for v in st.SP),
        ),
    )


def marked(uid):
    text = SCRIPTS[uid]
    if uid not in EVENTS:
        return text
    k, v = EVENTS[uid]
    if text.count(k) != 1:
        raise ValueError("Missing event location")
    return text.replace(k, v)


def clock(q):
    d = q.receipt
    return [[u[k] for k in ("start", "rime", "end")] for u in d["units"]]


def inspect(q, r, plan):
    doc = r.receipt
    y = r.audio
    times = doc["events"]
    if len(y) != len(q.audio) + sum(v.ms * 24 for p in plan.cues for v in p.events):
        raise ValueError("Incorrect event length")
    for u, v in zip(clock(q), clock(r), strict=True):
        if not np.array_equal(np.diff(u), np.diff(v)):
            raise ValueError("Changed vowel or onset")
    pieces = []
    last = 0
    for e in times:
        a, b = e["start"], e["end"]
        if (
            b - a != 24 * e["ms"]
            or e["requested_offset"] != e["quiet_before"]
            or pcm_hash(y[a:b]) != e["sha256"]
        ):
            raise ValueError("Invalid event")
        pieces.append(y[last:a])
        last = b
    pieces.append(y[last:])
    if not np.array_equal(np.concatenate(pieces), q.audio):
        raise ValueError("Speech changed")
    for gap in doc["rests"]:
        if "quiet" in gap:
            if sum(b - a for a, b in gap["quiet"]) != gap["requested"]:
                raise ValueError("Quiet segment changed")
    return [e["sha256"] for e in times]


def compare(sp, uid):
    a = corpus.setup(sp, drama.ALIAS.get(uid, uid))
    v = breathing.load(sp)
    p = cues.compile_line(marked(uid))
    if p.speech.text != corpus.TEXTS[drama.ALIAS.get(uid, uid)]:
        raise ValueError("Unexpected change of text")
    base = actor.speak(a, p.speech, p.lengths, identity=sp, text=p.original, strict=True)
    natural = player.render(
        a,
        p.speech,
        p.lengths,
        identity=sp,
        text=p.original,
        voice=VOICE,
        marks=p.tones,
        strict=True,
    )
    refs = read(st.DOCS / "readback.json")["pcm"]
    if uid in drama.SCRIPTS:
        src = refs[st.key(sp, uid)]
        for q, key in ((base, "baseline"), (natural, "global" if uid in drama.CRY else "off")):
            if q.receipt["sha256"] != src[key]:
                raise ValueError("W67 timing changed " + uid)
    fixed = timeline.align(natural, base)
    if clock(base) != clock(fixed) or len(base.audio) != len(fixed.audio):
        raise ValueError("Clock not restored")
    doc = fixed.receipt
    gaps = doc["rests"]
    for r in gaps:
        if r["stop"] - r["start"] != r["requested"]:
            raise ValueError("Wrong pause")
    pcm = dict(
        anchor=pcm_hash(base.audio), natural=pcm_hash(natural.audio), fixed=pcm_hash(fixed.audio)
    )
    times = {}
    for mode in MODES if p.cues else ("flow",):
        r = timeline.insert(fixed, p, v, emitter=partial(respire.emit, mode=mode), strict=True)
        times[mode] = inspect(fixed, r, p)
        pcm[mode] = pcm_hash(r.audio)
        if mode == "flow":
            entry = stage.from_plan(
                a, p, identity=sp, resonance=v, voice=VOICE, clock="fixed", strict=True
            )
            if not np.array_equal(r.audio, entry.audio):
                raise ValueError("Actor and programmatic clocks differ")
    return dict(
        pcm=pcm,
        times=times,
        pre=len(natural.audio),
        post=len(fixed.audio),
        onsets=int(np.sum(np.array(clock(base))[:, 0] != np.array(clock(natural))[:, 0])),
        n=len(clock(base)),
        pauses=len(gaps),
        lengths=len(doc["lengths"]),
        edits=len(doc["edits"]),
        before=[
            pauses.measure(natural.audio, (r["start"] + r["stop"]) * 0.5)
            for r in natural.receipt["rests"]
        ],
        after=[pauses.measure(fixed.audio, (r["start"] + r["stop"]) * 0.5) for r in gaps],
        requested=[r["requested_ms"] for r in gaps],
        movements=[r["clock_adjustment"] for r in gaps],
    )


def stats(rows):
    def count(k):
        return sum(r[k] for r in rows)

    def avg(k):
        return float(
            np.mean([abs(a - b) for r in rows for a, b in zip(r[k], r["requested"], strict=True)])
        )

    return dict(
        n=len(rows),
        pre_changed=sum(r["pre"] != r["post"] for r in rows),
        units=count("n"),
        pre_onsets=count("onsets"),
        post_onsets=0,
        gaps=count("pauses"),
        edits=count("edits"),
        lengths=count("lengths"),
        peak_samples=max(abs(t) for r in rows for t in r["movements"]),
        before=avg("before"),
        fixed=avg("after"),
        cues=sum(len(r["times"]["flow"]) for r in rows),
        unique_sounds=len(set(i for r in rows for i in r["times"]["flow"])),
    )


def summary(rows):
    return dict(
        summary={
            k: stats([r for r in rows if k == "all" or r["sp"] == k]) for k in ("all", *st.SP)
        },
        scripts={k: marked(k) for k in SCRIPTS},
        events={st.key(r["sp"], r["uid"]): r["times"] for r in rows},
    )


def show(q):
    print(q["summary"]["all"])


if __name__ == "__main__":
    panel.main(NAME, tag, CASES, compare, summary, show)
