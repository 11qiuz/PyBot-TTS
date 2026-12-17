"""W66c. Surface contours at equal timings and cost of connecting them."""

from __future__ import annotations
from dataclasses import replace
import numpy as np
from ..c0_dynamics.public import pcm_hash
from ..c0_dynamics.corpus import read
from ..harmonic_study import performance as pf, flow
from ..source_study import timed, ear
from . import (
    study as st,
    panel,
    actor,
    dialog_check as dc,
    lexical as lex,
    syllable as sy,
    corpus,
    confusion,
)

NAME = "tone_check"
MODULES = tuple(sorted(set((*dc.MODULES, *confusion.MODULES, "lexical", "corpus", NAME))))
TARGETS = {
    "old_hand": "手",
    "old_path": "边",
    "palm": "手",
    "hold": "手",
    "cup": "水",
    "umbrella": "伞",
    "owner": "收",
    "write": "手",
    "tomorrow": "买",
    "fruit": "点",
    "rice": "碗",
    "side": "边",
    "direction": "边",
    "twice": "遍",
    "repeat": "遍",
    "near": "边",
    "pair_hand": "手",
    "pair_take": "收",
    "pair_side": "边",
    "pair_round": "遍",
}
CASES = tuple((s, u) for s in st.SP for u in TARGETS)
ARMS = ("off", "level", "surface", "unlinked", "groups", "boundary", "T1", "T2", "T3", "T4")
BACKGROUNDS = ("moving", "focus")


def tag(record=False):
    corpus.tag()
    dc.tag()
    confusion.tag()
    return st.lock(NAME, MODULES, record, (*corpus.inputs(TARGETS), confusion.INDEX, ear.LIB))


def sample(a, uid):
    position = [i for i, q in enumerate(a.words) if q["hanzi"] == TARGETS[uid]]
    if len(position) != 1:
        raise ValueError("Ambiguous target")
    ix = position[0]
    t = corpus.TEXTS[uid].replace(TARGETS[uid], "**" + TARGETS[uid] + "**")
    script, req = timed.parse("[轻柔]" + t)
    focus = actor.prepare(a, script, req)
    moving = replace(focus, original=pf.time(flow.voice(a, "moving"), a.stage.t))
    return ix, dict(moving=moving, focus=focus)


def correct(a, item, ix, method):
    if method.startswith("T"):
        return lex.revise(a, item, a.words, marks=(lex.Mark(ix + 1, int(method[1:])),))
    if method == "unlinked":
        return lex.revise(a, item, a.words, "groups", continuous=False)
    return lex.revise(a, item, a.words, method)


def jumps(c):
    edges = c.voiced[1:] & c.voiced[:-1]
    return abs(np.diff(ear.st(c.f0_hz)))[edges]


def compare(sp, uid):
    a = corpus.setup(sp, uid)
    ix, bases = sample(a, uid)
    c = a.plan.control
    hz = float(np.median(c.f0_hz[c.voiced]))
    target = read(corpus.INDEX)["cases"][sp][uid]["moving"]
    pcm, scores = {}, {}
    for key in BACKGROUNDS:
        s = bases[key]
        t = actor.stage(a, s, actor.Style("off", "keep", False, 0.0))
        old = jumps(t.item.src.control)
        cache = {}
        pcm[key], scores[key] = {}, {}
        active = sy.active(t.item, ix)
        for m in ARMS:
            item, edits = correct(a, t.item, ix, m)
            u = item.src.control
            same = np.ones(len(u.voiced), bool)
            for v in edits:
                if v["applied"]:
                    same[sy.active(item, v["unit"] - 1)] = False
            if not np.array_equal(
                u.f0_hz[same], t.item.src.control.f0_hz[same]
            ) or not np.array_equal(item.spans, t.item.spans):
                raise ValueError("Edit escaped its target")
            j = jumps(u)
            excess = int(np.sum(j > np.maximum(old, 0.62) + 1e-7))
            if excess and m != "unlinked":
                raise ValueError("Unexpected pitch step")
            finger = u.f0_hz.tobytes()
            if finger not in cache:
                y, z = actor.emit(s, replace(t, item=item), True)
                x = ear.detect(y, item, a.words, hz)
                cache[finger] = pcm_hash(z.y), x
            h, obs = cache[finger]
            if m == "off":
                ref = obs
                if key == "moving" and h != target:
                    raise ValueError("W51 mismatched")
            pcm[key][m] = h
            local = sy.inspect(obs, item, ix)
            vocal = obs.pitch[active]
            sustained = np.mean(
                (vocal > 0.0) & (abs(ear.st(vocal) - ear.st(u.f0_hz[active])) <= 1.5)
            )
            k = sum(bool(e["applied"]) for e in edits)
            scores[key][m] = dict(
                focus=local,
                slopes={q: sy.slope(local, q) for q in ("command", "pitch", "alt")},
                pitch=float(obs.words[ix, 0]),
                voiced_frames=int(len(active)),
                nearby=obs.words[:, 0].tolist(),
                stable=float(sustained),
                edits=edits,
                count=k,
                peak=float(j.max()),
                extra=excess,
                spectral=float(np.sqrt(np.mean((obs.shape[active] - ref.shape[active]) ** 2))),
                changed=int(np.sum(~same)),
            )
    return dict(
        pcm=pcm,
        scores=scores,
        index=ix,
        target=TARGETS[uid],
        pinyin=[q["pinyin"] for q in a.words],
        lexical=[q["lexical_tone"] for q in a.words],
    )


def summary(rows):
    result = {}
    for key in BACKGROUNDS:
        d = {}

        def collect(m, group=rows):
            return [r["scores"][key][m] for r in group]

        for m in ARMS:
            table = collect(m)
            d[m] = dict(
                peak=max(p["peak"] for p in table),
                extra=sum(p["extra"] for p in table),
                affected=sum(p["extra"] > 0 for p in table),
                stable=float(np.mean([p["stable"] for p in table])),
                spectral=float(np.mean([p["spectral"] for p in table])),
                edits=sum(p["count"] for p in table),
            )
            for axis in ("command", "pitch", "alt"):
                td = {}
                for char in ("边", "手", "遍", "收", "all"):
                    samples = [r for r in rows if r["target"] == char or char == "all"]
                    limits = [z["slopes"][axis] for z in collect(m, samples)]
                    good = [f for f in limits if f is not None]
                    td[char] = dict(
                        total=len(limits),
                        read=len(good),
                        level=sum(abs(f) <= 1.0 for f in good),
                        rise=sum(f > 1.0 for f in good),
                        fall=sum(f < -1.0 for f in good),
                        median=float(np.median(good)) if good else None,
                    )
                d[m][axis] = td
        result[key] = d
    return dict(backgrounds=result)


def show(q):
    for bg, v in q["backgrounds"].items():
        for m, z in v.items():
            print(
                bg,
                m,
                round(z["peak"], 3),
                z["extra"],
                z["pitch"]["边"]["level"],
                z["pitch"]["all"]["read"],
                z["pitch"]["all"]["rise"],
                z["pitch"]["all"]["fall"],
            )


if __name__ == "__main__":
    panel.main(NAME, tag, CASES, compare, summary, show)
