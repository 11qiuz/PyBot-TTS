"""W84a. Restore 132--134 from text, then cross explicit tones and syllable lengths."""

from __future__ import annotations
import argparse
import json
from unittest.mock import patch
import numpy as np

from ..c0_dynamics.corpus import read, fingerprint
from ..c0_dynamics.public import pcm_hash
from ..c0_dynamics.control import HOP, stream, clean
from ..cyber_r4.say import write_wave
from ..phrase_study import actor, player
from ..segment_study import studio, solos, speak
from ..source_study import local, ear
from . import study as st, listener

NAME = "scenes"
INDEX = st.DOCS / (NAME + ".json")
DEPS = (*listener.DEPS, NAME)
SCENES = ("rain", "day")
NAMES = {"welt": 132, "huo": 133, "zhuang": 134}
VERSIONS = {
    "rain": ("base", "neutral", "low", "fall"),
    "day": ("base", "neutral", "flat", "rime", "fixed"),
}


def tag(record=False):
    if listener.tag() != read(listener.INDEX)["version"]:
        raise ValueError("Listening changed")
    return st.lock(
        NAME, DEPS, record, (listener.INDEX, studio.INDEX, solos.INDEX, ear.LIB, local.SOURCE)
    )


def enroll(sp):
    if sp not in st.SP:
        raise ValueError("Unknown voice")
    if sp != "welt" and local.metadata(local.ROOT) != read(local.SOURCE):
        raise ValueError("Changed enrollment")
    return speak.Actor(() if sp == "welt" else (local.source(sp),))


def script(key, version):
    if version not in VERSIONS[key]:
        raise ValueError("Unknown command")
    text = studio.SCENES[key]
    if version == "low":
        return text.replace("雨", "[字调 3]雨")
    if version == "fall":
        return text.replace("雨", "[字调 4]雨")
    if version == "rime":
        return text.replace("怕", "[韵长 225ms]怕")
    if version == "fixed":
        return text.replace("别怕", "[字长 180ms]别[字长 340ms]怕")
    return text


def flags(person, p, changes):
    return dict(
        identity=person.identity,
        changes=changes,
        resonance=person.resonance if p.cues else None,
        word_clock="onset",
        strict=True,
        diction=speak.preset("read"),
    )


def run(person, plan, p, changes, version):
    kwargs = flags(person, p, changes)
    if version == "neutral":
        kwargs["amount"] = 0.0
    if version == "flat":
        kwargs["style"] = actor.Style(pace=False)
    return speak.perform(plan, p, **kwargs)


def record(person, plan, p, changes, version):
    emit = actor.emit
    builds = player.build
    seen = []
    marks = []

    def capture(s, t, strict):
        if not seen:
            seen.extend([s, t])
        return emit(s, t, strict)

    def work(*a, **kw):
        q = builds(*a, **kw)
        marks.append(q)
        return q

    with patch.object(actor, "emit", capture), patch.object(player, "build", work):
        y = run(person, plan, p, changes, version)
    if len(marks) != 1 or marks[0].session is not seen[0]:
        raise ValueError("Ambiguous timing capture")
    return y, seen[0], seen[1].item


def timestamps(span):
    a, b, e = map(int, span)
    return [(e - a) * 5, (e - b) * 5]


def bins(x, n=6):
    x = np.asarray(x)
    if len(x) < n:
        return []
    return [float(np.median(p)) for p in np.array_split(x, n)]


def describe(z, a, s, t):
    d = z.receipt
    if d["sha256"] != pcm_hash(z.audio) or not all(
        e["requested_ms"] == e["milliseconds"] for e in d["rests"]
    ):
        raise ValueError("Audio or break")
    f = ear.pitch(z.audio, len(z.audio) // HOP, a.center)
    c = t.src.control
    out = []
    for k, w in enumerate(d["units"][:2]):
        _, b, e = t.spans[k]
        x, y = [round(w[n] / HOP) for n in ("rime", "end")]
        before = a.current.src.control
        _, m0, b0 = a.spans[k]
        orig = before.f0_hz[m0:b0]
        observed = f[x:y]
        cmd = c.f0_hz[b:e]
        if not np.isfinite(cmd).all():
            raise ValueError("Invalid emission")
        unit = d["units"][k]
        c0 = [(unit["end"] - unit[k]) / 24 for k in ("start", "rime")]
        out.append(
            dict(
                char=w["char"],
                reading=w["pronunciation"],
                plan=timestamps(a.spans[k]),
                stage=timestamps(a.plan.stage.t[k]),
                style=timestamps(s.original.spans[k]),
                delivered=timestamps(t.spans[k]),
                receipt=c0,
                origin=bins(orig[orig > 0]),
                command=bins(cmd[cmd > 0]),
                observed=bins(observed[observed > 0]),
                detected_ms=5 * int(np.sum(observed > 0)),
                voiced_ms=5 * int(np.sum(cmd > 0)),
            )
        )
    return dict(
        records=out,
        rests=[e["milliseconds"] for e in d["rests"]],
        center=float(a.center),
        edits=d["edits"],
        script=d["original_script"],
        pcm=d["sha256"],
    )


def filename(s, key, v):
    if s not in st.SP or v not in VERSIONS[key]:
        raise ValueError("Unknown scene")
    return st.DEST / "renders" / (s + "-" + key + "-" + v + ".wav")


def batch(job):
    sp, task = job
    person = enroll(sp)
    res = {}
    refs = read(solos.INDEX)["files"]
    for i, key in enumerate(SCENES, 1):
        base, marks = speak.compile_line(studio.SCENES[key])
        a, changes = person.prepare(base, marks, st.SEED)
        versions = {}
        prior = None
        for v in VERSIONS[key]:
            p, o = speak.compile_line(script(key, v))
            if o or p.speech.text != base.speech.text:
                raise ValueError("Text mismatch")
            z, s, t = record(person, a, p, changes, v)
            doc = z.receipt
            log = describe(z, a, s, t)
            if v == "base":
                prior = doc
                stem = str(NAMES[sp]) + f"-{i:02d}"
                if doc["sha256"] != refs[stem]["sha256"] or json.loads(json.dumps(doc)) != read(
                    solos.DEST / (stem + ".json")
                ):
                    raise ValueError("Archive mismatch")

            def timing(r):
                return (
                    r["frames"],
                    [[b[k] for k in ("after", "requested", "start", "stop")] for b in r["rests"]],
                    [[u[k] for k in ("start", "rime", "end")] for u in r["units"]],
                )

            if v in ("low", "fall") and timing(doc) != timing(prior):
                raise ValueError("Timing changed with pitch")
            if v == "fixed" and [q["receipt"][0] for q in log["records"]] != [180.0, 340.0]:
                raise ValueError("Lost word length")
            if v == "rime" and log["records"][1]["receipt"][1] != 225.0:
                raise ValueError("Lost vowel length")
            path = filename(sp, key, v)
            rec = path.with_suffix(".json")
            if task == "report" and not (rec.is_file() and path.is_file()):
                raise FileNotFoundError(path)
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                write_wave(path, z.audio, 24000)
            if fingerprint(path) != doc["sha256"]:
                raise ValueError("Scene audio changed")
            st.preserve(rec, doc)
            log["receipt"] = fingerprint(rec)
            versions[v] = log
            clean()
            print(sp, key, v, doc["sha256"][:8], flush=True)
        res[st.key(sp, key)] = versions
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=("record", "run", "report", "verify"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    h = tag(a.task == "record")
    if a.task in ("run", "report"):
        if a.task == "report" and not INDEX.exists():
            raise FileNotFoundError(INDEX)
        rows = stream(batch, [(s, a.task) for s in st.SP], a.workers)
        data = {k: v for g in rows for k, v in g.items()}
        st.preserve(INDEX, dict(version=h, cases=data))


if __name__ == "__main__":
    main()
