"""W65. Joint and isolated expression, externally imposed timing and two problem scenes."""

from __future__ import annotations
from dataclasses import asdict
import numpy as np
from ..c0_dynamics.corpus import read
from ..source_study import delivery, ear, pauses, scenes, timed
from . import study as st, lines, actor, transfer, schedule, panel

NAME = "dialog"
MODULES = tuple(sorted(set((*transfer.MODULES, *schedule.MODULES, "arc", "actor", NAME))))
SCRIPTS = {
    "walk": scenes.LINES["walk"].replace("[逐渐转为含笑]", "[试探，逐渐转为含笑]"),
    "walkjoin": "[提醒，轻声]你听，[停顿 355ms][松口气]雨已经停了。[停顿 520ms][试探，含笑]要不要一起出去*走走*？",
    "sound": scenes.LINES["sound"],
    "stay_neg": "[挽留]你先**别**走。",
    "lamp": "[轻声]灯还亮着。[停顿 370ms][试探，含笑]要不要去看看？",
    "shoes": "[温柔]鞋子都湿了，[停顿 210ms][试探，轻柔]要不要进来坐一会儿？",
    "ask": "[试探，轻柔]你愿意陪我，[停顿 225ms][挽留，温柔]再走一段路吗？",
    "again": "[挽留]让我再*看*一眼好吗？",
    "calling": "[呼唤]等等，[停顿 230ms][示警]前面有一辆车！",
    "wait": "[示警]别动，[停顿 220ms][安抚]等我过来！",
    "original": scenes.LINES["walk"],
    "unchanged": scenes.LINES["return"],
    "warn": "[示警]你先**别**走。",
    "order": "[命令]你先**别**走。",
    "probe": "[试探]你先**别**走。",
    "held": "[示警]你先[时长 510ms]**别走**[/时长]。",
    "push": "[示警]当心，[停顿 315ms]后面**有人**！",
    "window": "[提醒]小心，[停顿 325ms]窗户还开着！",
}
ALIAS = {
    **dict.fromkeys(("warn", "order", "probe", "held"), "stay_neg"),
    "original": "walk",
    "unchanged": "return",
}
ARMS = {
    "old": actor.Style("off", "keep", False),
    "direct": actor.Style("direct", "keep", False),
    "support": actor.Style("off", "free", False),
    "fixed": actor.Style("phrase", "keep", False),
    "fixed_air": actor.Style("phrase", "free", False),
    "tempo": actor.Style("phrase", "keep"),
    "balance": actor.Style("phrase", "carry"),
    "perform": actor.Style(),
}
CASES = tuple((s, k) for s in st.SP for k in SCRIPTS)
QUESTIONS = ("walk", "walkjoin", "lamp", "shoes")
WARNINGS = ("sound", "calling", "push", "wait")


def tag(record=False):
    transfer.tag()
    schedule.tag()
    return st.lock(NAME, MODULES, record, (*lines.inputs(), ear.LIB, scenes.INDEX))


def prepare(sp, uid):
    key = ALIAS.get(uid, uid)
    script, req = timed.parse(SCRIPTS[uid])
    if script.text != lines.TEXTS[key]:
        raise ValueError("Unplanned line change")
    a = lines.setup(sp, key)
    return a, actor.prepare(a, script, req)


def show_case(a, s, key, sp, uid):
    style = ARMS[key]
    q = actor.stage(a, s, style)
    y, z = actor.emit(s, q, True)
    result = actor.output(
        a,
        s,
        q,
        z,
        identity=dict(name=sp),
        text=SCRIPTS[uid],
        style=style,
        mode="auto",
        timing="shared",
    )
    return q, y, z, result


def compare(sp, uid):
    a, s = prepare(sp, uid)
    c = a.plan.control
    points = ear.anchors(a.stage.t, a.words, c.voiced)
    hz = np.median(c.f0_hz[c.voiced])
    data, pcm = {}, {}
    ref = None
    for key in ARMS:
        t, y, z, r = show_case(a, s, key, sp, uid)
        h = r.receipt
        pcm[key] = h["sha256"]
        item = t.item
        if key == "old" and uid in ("original", "unchanged", "sound"):
            old = read(lines.INDEX)["cases"][sp][ALIAS.get(uid, uid)].get("w61")
            if old and h["sha256"] != old:
                raise ValueError("Original scene did not match")
        if (
            not ARMS[key].pace
            and not s.literal
            and not np.array_equal(item.spans, s.original.spans)
        ):
            raise ValueError("Clock change")
        bad, n = delivery.verify_tone(a.plan, item, a.words)
        if bad or h["notice"]:
            raise ValueError("Unexpected tone or pause change")
        x = ear.detect(y, item, a.words, hz)
        if ref is None:
            ref = x
        gesture = [
            i
            for i, b in enumerate(s.score.beats)
            if b.action.kind == "warn" and not b.action.distance
        ]
        values = x.words
        data[key] = dict(
            measurement=ear.match(x, ref, points),
            commands=n,
            violations=bad,
            duration=len(z.y) / 24,
            automatic=t.automatic,
            forced=t.explicit,
            samples=item.spans.tolist(),
            words=values[:, :5].tolist(),
            warn=values[gesture, :2].tolist(),
            events=[pauses.info(z.y, e) for e in z.events],
            heard=[q["char"] for q in h["units"]],
        )
    if uid == "unchanged" and len(set(pcm.values())) != 1:
        raise ValueError("Idle scene changed")
    return dict(pcm=pcm, scores=data)


def final_step(y):
    a, b = np.array(y["words"])[-2:, 0]
    return None if min(a, b) <= 0 else float(12 * np.log2(b / a))


def summary(rows):
    result = {}
    for key in ARMS:
        a = [x["scores"][key] for x in rows]
        events = [e for y in a for e in y["events"]]
        if any(e["stop"] - e["start"] != e["requested"] for e in events):
            raise ValueError("Unmatched pauses")
        for uid in SCRIPTS:
            lists = [
                [(e["after"], e["requested"]) for e in r["scores"][key]["events"]]
                for r in rows
                if r["uid"] == uid
            ]
            if lists[1:] != lists[:-1]:
                raise ValueError("Voices changed requested pauses")
        questions = [x["scores"][key] for x in rows if x["uid"] in QUESTIONS]
        steps = [final_step(t) for t in questions]
        warnings = [x["scores"][key]["warn"][0] for x in rows if x["uid"] in WARNINGS]
        result[key] = dict(
            style=asdict(ARMS[key]),
            commands=sum(y["commands"] for y in a),
            events=len(events),
            forced=sum(len(y["forced"]) for y in a),
            violations=sum(y["violations"] for y in a),
            ms42=float(np.mean([abs(e["ms42"] - e["requested_ms"]) for e in events])),
            medians=steps,
            available=sum(z is not None for z in steps),
            rise=sum(z is not None and z > 1.0 for z in steps),
            warnings=warnings,
            **{
                q: sum(y["measurement"][q] for y in a)
                for q in (
                    "pairs",
                    "reverse",
                    "missing",
                    "flat",
                    "alt_pairs",
                    "alt_reverse",
                    "alt_flat",
                    "alt_missing",
                )
            },
        )
    return dict(arms=result, scripts=SCRIPTS, questions=QUESTIONS, warnings=WARNINGS)


def show(q):
    for key, y in q["arms"].items():
        print(
            key,
            *[
                y[k]
                for k in (
                    "events",
                    "commands",
                    "violations",
                    "available",
                    "rise",
                    "reverse",
                    "alt_reverse",
                )
            ],
            round(y["ms42"], 2),
        )


if __name__ == "__main__":
    panel.main(NAME, tag, CASES, compare, summary, show)
