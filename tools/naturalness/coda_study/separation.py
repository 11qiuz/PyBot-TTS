"""W85a. Where does the separation between lexical 3 and 4 change?"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from unittest.mock import patch
import numpy as np

from ..c0_dynamics.control import stream, clean, HOP
from ..articulation_study import bend
from ..c0_dynamics.corpus import read
from ..c0_dynamics.public import pcm_hash
from ..segment_study import studio, speak
from ..source_study import ear
from . import scenes, study as st

NAME = "separation"
INDEX = st.DOCS / (NAME + ".json")
DEPS = (*scenes.DEPS, NAME)
# Counterfactual readings change only the explicit input tone, not the text.
CASES = {
    "original": ("yu", studio.SCENES["rain"]),
    "short": ("yu", "[松口气]雨停了。"),
    "listen": ("qing", "[松口气]请听我说完。"),
    "wait": ("deng", "[松口气]等天亮了再走。"),
    "young": ("xiao", "[松口气]小心脚下。"),
    "many": ("hao", "[松口气]好多年没见了。"),
    "door": ("ba", "[松口气]把门关上吧。"),
    "wake": ("xing", "[松口气]醒来就好多了。"),
    "where": ("na", "[松口气]哪条路都行。"),
    "walk": ("zou", "[松口气]走慢一点吧。"),
    "hand": ("shou", "[松口气]手放下吧。"),
    "buy": ("mai", "[松口气]买到了就回来。"),
    "write": ("xie", "[松口气]写信就可以了。"),
    "tell": ("jiang", "[松口气]讲完了就回去吧。"),
}
STEPS = (
    "expect",
    "event",
    "grid",
    "path",
    "native",
    "centered",
    "scaled",
    "vowels",
    "connected",
    "preflow",
    "warped",
    "moving",
    "stage",
    "delivered",
)


def tag(record=False):
    if scenes.tag() != read(scenes.INDEX)["version"]:
        raise ValueError("W84a changed")
    return st.lock(NAME, DEPS, record, (scenes.INDEX, ear.LIB))


def points(x):
    y = np.asarray(x, dtype=float)
    if not np.isfinite(y).all() or len(y) < 5:
        raise ValueError("Insufficient pitch support")
    return [float(np.median(b)) for b in np.array_split(y, 5)]


def describe(c, span, ref):
    _, a, b = map(int, span)
    z = c.f0_hz[a:b][c.voiced[a:b]]
    return points(12 * np.log2(z / ref))


def get_plan(who, name, tone):
    from pybot_cyber_larynx import _connected as core, _dialogue_plan as dialogue

    grid, art, con, warp = dialogue.grid, core.articulate, core._connect, core.reflow
    vowels = core._vowels
    py, text = CASES[name]
    # Mark both arms using the same entry. The three-tone original must reproduce W84.
    script = text.replace("[松口气]", "[松口气][读音 " + py + str(tone) + "]", 1)
    p, o = speak.compile_line(script)
    logs = []
    data = {}

    def transfer(m, u, i, c):
        ret = grid(m, u, i, c)
        if i == 0:
            w = u.units[i]
            k = w["motion"]
            src = m.v.tokens[k]
            if (
                w["pinyin"] != py + str(tone)
                or int(w["tone"]) != tone
                or int(src["tone"]) != tone
            ):
                raise ValueError("Unexpected surface form")
            logs.append(
                dict(
                    expect=points(w["expect"][:16]),
                    event=points(m.a.F[k] + w["adjust"]),
                    grid=points(ret[2][ret[3] >= 0]),
                    motion=int(k),
                    reading=w["pinyin"],
                    token=[str(src["onset"]), str(src["final"]), int(src["tone"])],
                    mix=float(c.tone),
                    span=list(map(int, u.spans[i])),
                )
            )
        return ret

    def color(r, *a, **kw):
        data["span"] = span = r.spans[0]
        data["path"] = describe(r.control, span, 238.0)
        data["native"] = describe(kw["native"], span, 238.0)
        native = kw["native"]
        active = native.f0_hz[native.voiced]
        med = float(np.median(12 * np.log2(active / 238.0)))
        data["phrase_median"] = med
        data["centered"] = [x - med for x in data["native"]]
        return art(r, *a, **kw)

    def resonance(a, ref):
        _, b, end = data["span"]
        mask = (a.frames >= b) & (a.frames < end)
        data["scaled"] = points(a.pitch[mask])
        data["secondary"] = points(a.color_pitch[mask])
        out = vowels(a, ref)
        data["vowels"] = points(out[mask])
        return out

    def attach(a, t, ref, hz, accent, stress):
        x = con(a, t, ref, hz, accent, stress)
        data["connected"] = describe(x, data["span"], hz)
        data["hz"] = float(hz)
        return x

    def flow(c, dt):
        data["preflow"] = describe(c, data["span"], data["hz"])
        out = warp(c, dt)
        projected = np.searchsorted(bend.project(dt, out.voiced), np.asarray(data["span"]) - 0.5)
        data["warped"] = describe(out, projected, data["hz"])
        return out

    with ExitStack() as runner:
        for obj, key, new in (
            (dialogue, "grid", transfer),
            (core, "articulate", color),
            (core, "_vowels", resonance),
            (core, "_connect", attach),
            (core, "reflow", flow),
        ):
            runner.enter_context(patch.object(obj, key, new))
        a, changes = who.prepare(p, o, st.SEED)
    if (
        len(changes) != 1
        or not logs
        or any(q != logs[0] for q in logs)
        or not np.isclose(a.center, data["hz"])
    ):
        raise ValueError("Ambiguous tonal selection")
    del data["span"]
    data.update(logs[0])
    data.update(
        moving=describe(a.current.src.control, a.spans[0], a.center), plan_calls=len(logs)
    )
    return a, p, changes, data


def measure(who, sp, name, tone):
    a, p, changes, data = get_plan(who, name, tone)
    z, s, t = scenes.record(who, a, p, changes, "base")
    rec = z.receipt
    if rec["sha256"] != pcm_hash(z.audio):
        raise ValueError("Wave mismatch")
    if (
        name == "original"
        and tone == 3
        and rec["sha256"] != read(scenes.INDEX)["cases"][sp + "_rain"]["base"]["pcm"]
    ):
        raise ValueError("Canonical script mismatch")
    unit = rec["units"][0]
    b, e = (round(unit[k] / HOP) for k in ("rime", "end"))
    if unit["pronunciation"] != data["reading"] or not all(
        u["requested_ms"] == u["milliseconds"] for u in rec["rests"]
    ):
        raise ValueError("Unexpected phonetics or clock")
    y = ear.pitch(z.audio, len(z.audio) // HOP, a.center)[b:e]
    v = y[y > 0]
    data.update(
        stage=describe(t.src.control, t.spans[0], a.center),
        rime_ms=5 * (e - b),
        detected_ms=5 * len(v),
        char=unit["char"],
        sha256=rec["sha256"],
        delivered=points(12 * np.log2(v / a.center)),
        text=p.speech.text,
    )
    return data


def batch(sp):
    who = scenes.enroll(sp)
    res = {}
    for name in CASES:
        group = res[st.key(sp, name)] = {}
        for tone in (3, 4):
            group[str(tone)] = measure(who, sp, name, tone)
            clean()
        if group["3"]["text"] != group["4"]["text"] or group["3"]["char"] != group["4"]["char"]:
            raise ValueError("Different text in tonal pair")
        print(sp, name, group["3"]["reading"], group["4"]["reading"], flush=True)
    return res


def verify(data):
    if set(data) != {st.key(sp, name) for sp in st.SP for name in CASES}:
        raise ValueError("Incomplete grid")
    for k, pair in data.items():
        if set(pair) != {"3", "4"}:
            raise ValueError(k)
        for code, d in pair.items():
            if not d["reading"].endswith(code) or not all(
                len(d[u]) == 5 and np.isfinite(d[u]).all() for u in STEPS
            ):
                raise ValueError(k)
    return data


def main():
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=("record", "run", "verify"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    h = tag(a.task == "record")
    if a.task == "run":
        groups = stream(batch, list(st.SP), a.workers)
        cases = verify({k: g for q in groups for k, g in q.items()})
        st.preserve(INDEX, dict(version=h, cases=cases))
    if a.task != "record":
        doc = read(INDEX)
        if doc["version"] != h:
            raise ValueError("Version changed")
        print("Paired", len(verify(doc["cases"])), flush=True)


if __name__ == "__main__":
    main()
