"""SV1. Freeze all text-only outputs before starting any neural judge."""

from __future__ import annotations

from pathlib import Path
import argparse
import time
from ..c0_dynamics.control import stream
from ..cyber_r4.say import write_wave
from ..cyber_r52 import corpus
from ..coda_study import study as parent
from . import study as st

from dataclasses import replace
from unittest.mock import patch
import numpy as np
from ..segment_study import speak, direct
from ..phrase_study import player
from ..c0_dynamics.control import validate, clean
from ..c0_dynamics.public import pcm_hash
from ..c0_dynamics.render import speech
from ..harmonic_study import examples as ex, mixture
from ..register_study import legato
from ..source_study import local


def enroll(sp):
    return speak.Actor(() if sp == "welt" else (local.source(sp),))


def compile_once(who, sp, text, seed):
    p, overrides = speak.compile_line(text)
    if overrides or p.speech.text != text:
        raise ValueError("Plain input changed")
    parent, entry = (player.scripts, "from_text") if sp == "welt" else (player.speakers, "native")
    old = getattr(parent, entry)
    found = []

    def capture(*args, **kwargs):
        res = old(*args, **kwargs)
        if sp == "welt":
            c, _, _ = res
            found.append(speech(c, seed))
        else:
            (c, s, _, _), wav = res
            if s != seed or pcm_hash(speech(c, seed)) != pcm_hash(wav):
                raise ValueError("Unexpected local R52 control")
            found.append(wav)
        return res

    with patch.object(parent, entry, capture):
        a, changes = who.prepare(p, overrides, seed)
    if len(found) != 1 or changes or a.current.src.seed != seed:
        raise ValueError("Ambiguous baseline")
    return a, found[0]


def act(who, a, script, amount=1):
    p, o = speak.compile_line(script)
    if o or p.cues:
        raise ValueError("Unexpected event")
    return speak.perform(
        a,
        p,
        identity=who.identity,
        word_clock="onset",
        diction=speak.preset("read"),
        strict=True,
        amount=float(amount),
    )


def plain(who, a):
    g = []
    render = ex.render

    def capture(src):
        g.append(src)
        return render(src)

    with patch.object(ex, "render", capture):
        out = direct.render(a, diction=speak.preset("read"), identity=who.identity)
    if len(g) != 1 or pcm_hash(out.audio) != out.receipt["sha256"]:
        raise ValueError("Unexpected direct call")
    return out, g[0]


def shifted(src, st):
    c = src.control.copy()
    v = c.voiced
    c.f0_hz[v] *= np.exp2(st / 12.0)
    power = mixture.power(src)
    alt = legato.power(replace(src, control=validate(c)), power)
    if not np.allclose(mixture.power(alt), power, atol=1e-15, rtol=1e-8):
        raise ValueError("Expected power changed")
    if not np.allclose(
        12 * np.log2(alt.control.f0_hz[v] / src.control.f0_hz[v]), st, atol=1.0e-5
    ):
        raise ValueError("Pitch dose")
    y = ex.render(alt)
    clean()
    return y


NAME = "synthesis"
INDEX = st.DOCS / (NAME + ".json")
DEST = st.CACHE / NAME
PRIMARY = ("r52", "moving", "read", "stage")
PITCH = {"down": -2, "up": 2}
TAGS = {
    "soft": "轻柔",
    "relief": "松口气",
    "contained": "压抑愤怒",
    "call": "大喊",
    "tear": "哭腔",
    "urgent": "示警，大喊",
    "serious": "认真",
}
REPEAT = {"seedA": 30100, "seedB": 60200}
FOCUS = ("dev10", "fresh12")
EXTRA = ("one", "native12")


def add_prompt(target):
    d = st.read(st.P9)["targets"]["welt"]
    if target == "one":
        return [d["f5_prompt"]]
    if target in ("welt", "native12"):
        return d["ref_tiers"]["30s"]["clips"]
    raise ValueError(target)


def tag(record=False):
    pins = dict(parent.inherit())
    if (
        st.sha(st.STAGE) != st.PIN
        or st.sha(parent.PARENT / "input.sha256")
        != parent.origin()["snapshot"][st.rel(parent.PARENT / "input.sha256")]
    ):
        raise ValueError("W79 lock mismatch")
    for p, h in pins.items():
        if st.sha(p) != h:
            raise ValueError("Drift " + str(p))
    refs = st.read(st.LOCAL)
    for target in st.SP[1:]:
        p = st.local_path(target)
        if st.sha(p) != refs[target]["sha256"] or local.source(target) != p:
            raise ValueError("Changed local speaker reference")
    points = [*add_prompt("welt"), *add_prompt("one")]
    files = [
        *pins,
        st.STAGE,
        parent.PARENT / "input.sha256",
        parent.HERE / "study.py",
        st.P9,
        st.LOCAL,
        Path(__file__).resolve(),
        st.CODE / "cyber_r52/corpus.py",
        st.DIRECT / "freeze.json",
    ]
    for r in points:
        p = Path(r["wav"])
        if st.sha(p) != r["sha256"]:
            raise ValueError("Voice sources changed")
        files.append(p)
    files.extend(st.R52 / "mf" / (name + "_Calibrated.json") for name in corpus.SETS)
    return st.lock(NAME, files, record, external={k: v["sha256"] for k, v in refs.items()})


def prompts():
    data = []
    for group in corpus.SETS:
        rows = st.read(st.R52 / "mf" / (group + "_Calibrated.json"))
        for r in rows:
            if r["sp"] != "welt":
                continue
            uid = r["uid"]
            if not uid.isidentifier() or r["version"] != st.OLD or r["corpus"] != group:
                raise ValueError("Unknown release")
            data.append(
                dict(uid=uid, seed=r["seed"], text=r["text"], corpus=group, prior=r["sha256"])
            )
    if len(data) != 162 or any(len(set(r[k] for r in data)) != 162 for k in ("text", "uid")):
        raise ValueError("Expected the complete development set")
    return data


def arms(target, row):
    return (
        PRIMARY
        if target in EXTRA or row["corpus"] not in FOCUS
        else (*PRIMARY, *PITCH, *TAGS, *REPEAT)
    )


def panel():
    rows = prompts()
    for target in (*st.SP, *EXTRA):
        yield target, [r for r in rows if target in st.SP or r["corpus"] == "dev10"]


def wav(target, uid, m):
    if not all(s.isidentifier() for s in (target, uid, m)):
        raise ValueError("Invalid stimulus id")
    return DEST / target / uid / (m + ".wav")


def note(path, y):
    if not np.isfinite(y).all() or np.max(abs(y)) >= 1.0 or np.max(abs(y)) < 0.0001:
        raise ValueError("Silent, invalid or clipped signal")
    h = pcm_hash(y)
    if not path.exists():
        write_wave(path, y, 24000)
    if st.sha(path) != h:
        raise ValueError("Changed audio " + str(path))
    return h


def measure(who, target, row):
    uid = row["uid"]
    seed = row["seed"]
    text = row["text"]
    a, y = compile_once(who, target, text, seed)
    q, src = plain(who, a)
    base = {}
    for m in arms(target, row):
        receipt = None
        script = text
        offset = REPEAT.get(m, 0)
        if m == "r52":
            out = y
        elif m == "moving":
            out = ex.render(a.current.src)
        elif m == "read":
            out, receipt = q.audio, q.receipt
        elif m in PITCH:
            out = shifted(src, PITCH[m])
            if len(out) != len(q.audio):
                raise ValueError("Unexpected pitch clock")
        elif m in REPEAT:
            b, _ = compile_once(who, target, text, seed + offset)
            v, _ = plain(who, b)
            out, receipt = v.audio, v.receipt
        elif m == "stage" or m in TAGS:
            if m in TAGS:
                script = "[" + TAGS[m] + "]" + text
            try:
                v = act(who, a, script)
            except ValueError as exc:
                base[m] = dict(error=str(exc), script=script, seed=seed)
                continue
            out, receipt = v.audio, v.receipt
            if receipt["text"] != text or receipt["original_script"] != script:
                raise ValueError("Unexpected stage text")
        else:
            raise ValueError("Unknown condition")
        dest = wav(target, uid, m)
        h = note(dest, out)
        if target == "welt" and m == "r52" and h != row["prior"]:
            raise ValueError("R5.2 mismatch " + uid)
        result = dict(sha256=h, frames=len(out), seed=seed + offset, script=script)
        if receipt is not None:
            if (
                receipt["sha256"] != h
                or receipt["seed"] != seed + offset
                or receipt["source"] != "text"
            ):
                raise ValueError("Receipt mismatch")
            p = dest.with_suffix(".json")
            st.save(p, receipt)
            result.update(receipt=st.sha(p), notice=receipt.get("notice", []))
        base[m] = result
        clean()
    return dict(target=target, row=row, center=float(a.center), arms=base)


def verify_case(target, row, case):
    if (
        row != case["row"]
        or target != case["target"]
        or set(case["arms"]) != set(arms(target, row))
    ):
        raise ValueError("Wrong cell keys")
    for m, r in case["arms"].items():
        path = wav(target, row["uid"], m)
        if "error" in r:
            if m not in (*TAGS, "stage") or not r["error"] or path.exists():
                raise ValueError("Ambiguous failure")
            continue
        if st.sha(path) != r["sha256"] or (
            "receipt" in r and st.sha(path.with_suffix(".json")) != r["receipt"]
        ):
            raise ValueError("Media mismatch")
        if r["seed"] != row["seed"] + REPEAT.get(m, 0):
            raise ValueError("Changed seed")
        if target == "welt" and m == "r52" and r["sha256"] != row["prior"]:
            raise ValueError("Wrong R52")
    return True


def batch(job):
    target, rows, h, task, slot = job
    start = time.perf_counter()
    who = None
    output = []
    for j, r in enumerate(rows, 1):
        path = wav(target, r["uid"], "read").with_name("record.json")
        if (not path.exists() and task == "run") or task == "repeat":
            if who is None:
                who = (
                    enroll(target)
                    if target in st.SP
                    else speak.Actor(tuple(Path(k["wav"]) for k in add_prompt(target)))
                )
            item = measure(who, target, r)
            st.save(path, dict(version=h, case=item))
        d = st.read(path)
        if d["version"] != h or not verify_case(target, r, d["case"]):
            raise ValueError("Signature changed")
        output.append((target + "_" + r["uid"], st.sha(path)))
        if j == 1 or j % 10 == 0 or j == len(rows):
            print(target, slot, j, len(rows), round(time.perf_counter() - start, 2), flush=True)
    return output


def main():
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=("record", "run", "repeat", "verify"))
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--parts", type=int, default=2)
    opt = p.parse_args()
    clean()
    h = tag(opt.task == "record")
    if opt.task == "record":
        print(h)
        return
    if opt.task != "run" and not INDEX.exists():
        raise FileNotFoundError(INDEX)
    if not 1 <= opt.parts <= 4:
        raise ValueError("Invalid split")
    jobs = []
    for target, rows in panel():
        n = opt.parts if target in st.SP else 1
        jobs.extend((target, rows[k::n], h, opt.task, k) for k in range(n))
    entries = {k: v for items in stream(batch, jobs, opt.workers) for k, v in items}
    if len(entries) != 506 or tag() != h:
        raise ValueError("Incomplete run or drift")
    st.save(INDEX, dict(version=h, cases=entries))
    print("Verified", len(entries), "voice-text blocks", flush=True)


if __name__ == "__main__":
    main()
