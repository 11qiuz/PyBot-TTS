"""SV3. Preserve the historical takes and re-read the same words at fixed settings."""

from __future__ import annotations
from pathlib import Path
import argparse
from . import study as st, synthesis as syn
from ..c0_dynamics.control import stream, clean
from ..segment_study import studio
from ..source_study import local

NAME = "context"
INDEX = st.DOCS / (NAME + ".json")
DEST = st.CACHE / NAME
OLD = st.WORK / "Downloads/PyBotTTS-Performance/renders"
RAIN = st.WORK / "Downloads/PyBotTTS-Welt-Harmonics/renders/moving-45b2a2884ab7.wav"
OLD_EXAMPLES = {
    "inward": "zhuang-touch_low-off",
    "outward": "zhuang-touch-off",
    "warn": "cue-welt-back-flow",
}
SEED = 6391


def old_path(key):
    return OLD / (OLD_EXAMPLES[key] + ".wav")


def tag(record=False):
    syn.tag()
    docs = st.REPO / "docs"
    hist = docs / "phrase_study/stage-w68d.json"
    wet = docs / "harmonic_study/stage-w52d.json"
    files = [
        Path(__file__).resolve(),
        st.DOCS / "synthesis-lock.json",
        st.REPO / "docs/coda_study/scenes.json",
        hist,
        wet,
        RAIN,
        local.INDEX,
    ]
    if st.read(wet)["snapshot"][st.rel(RAIN)] != st.sha(RAIN):
        raise ValueError("Short rain changed")
    prior = st.read(hist)["snapshot"]
    for k in OLD_EXAMPLES:
        p = old_path(k)
        for q in (p, p.with_suffix(".json")):
            if st.sha(q) != prior[st.rel(q)]:
                raise ValueError(k)
            files.append(q)
    for s in local.LABELS:
        for uid in ("label", "rain"):
            for arm in ("plan", "moving"):
                path = local.old(s, uid, arm)
                if st.sha(path) != st.read(local.INDEX)["cases"][s][uid][arm]:
                    raise ValueError("Legacy enrollment")
                files.append(path)
    return st.lock(NAME, files, record)


def variants(sp):
    cases = {
        "touch": {
            k: st.read(old_path(k).with_suffix(".json"))["original_script"]
            for k in ("inward", "outward")
        },
        "back": {"warn": st.read(old_path("warn").with_suffix(".json"))["original_script"]},
        "short": {"plain": "雨停了。"},
        "star": {"plain": st.read(local.INDEX)["cases"]["huo"]["rain"]["text"]},
        "rain": {"performed": studio.SCENES["rain"]},
        "day": {"performed": studio.SCENES["day"]},
    }
    if sp in local.LABELS:
        cases["label"] = {"plain": st.read(local.INDEX)["cases"][sp]["label"]["text"]}
    return cases


def line(task, who, sp, key, arms):
    items = {m: syn.speak.compile_line(t)[0] for m, t in arms.items()}
    main = next(iter(items.values()))
    text = main.speech.text
    if any(p.speech.text != text for p in items.values()):
        raise ValueError("Unpaired contexts")
    a, r52 = syn.compile_once(who, sp, text, SEED)
    raw, _ = syn.plain(who, a)
    waves = {"r52": r52, "moving": syn.ex.render(a.current.src), "read": raw.audio}
    scripts = dict.fromkeys(waves, text)
    ledger = {"read": raw.receipt}
    if "plain" not in arms:
        for m, p in [("neutral", main), *items.items()]:
            q = syn.speak.perform(
                a,
                p,
                identity=who.identity,
                resonance=who.resonance if p.cues else None,
                diction=syn.speak.preset("read"),
                strict=True,
                word_clock="onset",
                amount=0.0 if m == "neutral" else 1.0,
            )
            d = q.receipt
            if (
                d["text"] != text
                or d["original_script"] != p.original
                or any(b["requested_ms"] != b["milliseconds"] for b in d["rests"])
            ):
                raise ValueError("Timing or reading mismatch")
            ledger[m] = d
            waves[m] = q.audio
            scripts[m] = p.original
    result = {}
    for m, wave in waves.items():
        path = DEST / sp / key / (m + ".wav")
        if task == "repeat" and not path.exists():
            raise FileNotFoundError(path)
        h = syn.note(path, wave)
        result[m] = dict(sha256=h, frames=len(wave), script=scripts[m], file=st.rel(path))
        if m in ledger:
            d = ledger[m]
            if d["sha256"] != h:
                raise ValueError("Receipt drift")
            dest = path.with_suffix(".json")
            st.save(dest, d)
            result[m].update(receipt=st.sha(dest), amount=d.get("amount"))
    if key in ("rain", "day"):
        scene = st.read(st.REPO / "docs/coda_study/scenes.json")["cases"][sp + "_" + key]
        for m, prev in (("neutral", "neutral"), ("performed", "base")):
            if result[m]["sha256"] != scene[prev]["pcm"]:
                raise ValueError("W84a overlap")
    clean()
    return dict(sp=sp, text=text, uid=key, seed=SEED, arms=result)


def job(pair):
    sp, task = pair
    who = syn.enroll(sp)
    result = {}
    for key, arms in variants(sp).items():
        result[key] = line(task, who, sp, key, arms)
        print(sp, key, flush=True)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=("record", "run", "repeat", "verify"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    h = tag(a.task == "record")
    if a.task == "record":
        print(h)
        return
    if a.task in ("run", "repeat"):
        if a.task == "repeat" and not INDEX.exists():
            raise FileNotFoundError(INDEX)
        results = stream(job, [(s, a.task) for s in st.SP], a.workers)
        st.save(INDEX, dict(version=h, data=dict(zip(st.SP, results, strict=True))))
    result = st.read(INDEX)
    if result["version"] != h:
        raise ValueError("Historical context mismatch")
    for s in st.SP:
        rows = result["data"][s]
        if set(rows) != set(variants(s)):
            raise ValueError("Missing prompts")
        for r in rows.values():
            for v in r["arms"].values():
                path = st.checked(st.WORK, v["file"])
                if st.sha(path) != v["sha256"] or (
                    "receipt" in v and st.sha(path.with_suffix(".json")) != v["receipt"]
                ):
                    raise ValueError("Context changed")


if __name__ == "__main__":
    main()
