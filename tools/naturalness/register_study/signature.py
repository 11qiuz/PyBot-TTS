"""W23b. Independent timbre profiles for the feedback examples and text reconstructions."""

from __future__ import annotations
import argparse
import soundfile as sf
from ..c0_dynamics.corpus import save, read, fingerprint
from ..c0_dynamics.control import HOP, analyse, clean
from ..c0_dynamics.render import speech
from ..c0_dynamics.public import pcm_hash
from . import (
    listener as ls,
    listener_fit,
    listener_test,
    corpus,
    spoken_test,
    delivery,
    open_controls,
    posture_audio,
    lingual,
    cross_rate,
    extended,
    continuity_response,
    heard,
)
from .freeze import lock

NAME = "signature"
ROOT = corpus.CACHE / NAME
CASES = corpus.DOCS / "observations.json"
CANDIDATES = ("r52", "w3", "w8", "w19", "drive", "linked", "compact", "aware")
STRONG = ("color", "detail", "motion", "spread")
PRIMARY = tuple(
    (a, b, k + m)
    for a, b in (("w3", "r52"), ("w19", "w3"), ("linked", "w3"), ("compact", "w3"))
    for k in STRONG
    for m in ("_error", "_parts", "_between")
)
EXTRA = tuple(
    (a, b, k + m)
    for a, b in [
        *((a, "mic") for a in ("c0", *CANDIDATES)),
        ("aware", "linked"),
        ("w19", "w3"),
        ("linked", "w3"),
        ("drive", "w3"),
        ("compact", "w3"),
    ]
    for k in ls.UNITS
    for m in ("", "_distance", "_between", "_weak", "_error", "_parts")
    if (a, b, k + m) not in PRIMARY
)


def verify(record=False):
    return lock(
        NAME,
        {"a": listener_test.verify()},
        ("signature",),
        record=record,
        observed=ROOT.exists() or CASES.exists(),
        extras=(
            continuity_response.INDEX,
            heard.INDEX,
        ),
    )


def render(c, s, w, b):
    out = dict(r52=speech(c, s))
    out.update({k: delivery.infer(c, s, w, b, k) for k in CANDIDATES[1:-1]})
    out["aware"] = cross_rate.infer(c, s, w, b)
    return out


def measure(r, tag):
    waves = render(corpus.load(r, True), r["seed"], *extended.plan(r))
    mic = corpus.reference(r)
    t = analyse(mic) if r["part"] in ("eval", "longcheck") else open_controls.load(r)
    waves["c0"] = speech(t, r["seed"])
    scores = {k: ls.full(y, listener_fit.load()) for k, y in dict(waves, mic=mic).items()}
    clean()
    return dict(
        uid=r["uid"],
        source=r["source"],
        sp="welt",
        version=tag,
        part=r["part"],
        scores=scores,
        hashes={k: pcm_hash(y) for k, y in waves.items()},
    )


def run(tag, workers, report, part="probe", name=NAME):
    if (part == "probe") != (name == NAME):
        raise ValueError("Separate registration required")
    spoken_test.study(tag, workers, report, part, name, measure, PRIMARY, EXTRA)


def case_data(n):
    if n <= 17:
        return heard.heard(n)
    rows = read(continuity_response.INDEX)["items"]
    d = next(t for t in rows if t["file"].startswith(str(n) + "-"))
    p = corpus.DEST / d["file"]
    if fingerprint(p) != d["sha256"]:
        raise ValueError("Wrong original")
    y, s = sf.read(p)
    if s != 24000 or len(y) != d["frames"]:
        raise ValueError("Damaged samples")
    return d, {u["label"]: y[u["start"] : u["start"] + u["frames"]] for u in d["takes"]}


def fronts(y, t):
    borders = [(int(t[i, 0]) * HOP, int(t[j - 1, 2]) * HOP) for i, j in ((0, 7), (7, 10))]
    x = ls.read(y)
    parts = []
    for a, b in borders:
        m = ls.select(x, a, b)
        table = ls.evaluate(ls.vector(x, m), listener_fit.load())
        table.update(start=a, stop=b, n=int(m.sum()))
        parts.append(table)
    return parts


def examples(tag, report):
    ex, c, w, b = heard.question()
    out = {}
    for n in (1, 10, 16, 17, 24, 25, 26):
        d, waves = case_data(n)
        rows = {k: ls.full(y, listener_fit.load()) for k, y in waves.items()}
        if n in (1, 24, 25):
            for k, y in waves.items():
                rows[k]["parts"] = fronts(y, b)
        out[d["file"]] = dict(file=d["sha256"], results=rows)
    for old, _, d, c, w, b, s in posture_audio.examples():
        k = "current_" + str(old)
        waves = render(c, s, w, b)
        rows = {name: ls.full(y, listener_fit.load()) for name, y in waves.items()}
        if old == 1:
            for name, y in waves.items():
                rows[name]["parts"] = fronts(y, b if name == "r52" else lingual.project(b, c))
        out[k] = dict(uid=d["uid"], results=rows)
    clean()
    z = dict(version=tag, cases=out)
    if not report and not CASES.exists():
        save(CASES, z)
    if read(CASES) != z:
        raise ValueError("Changed individual reports")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("record", "verify", "run", "report", "cases", "check_cases"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    tag = verify(a.task == "record")
    print(tag, flush=True)
    if a.task in ("run", "report"):
        run(tag, a.workers, a.task == "report")
    if a.task in ("cases", "check_cases"):
        examples(tag, a.task == "check_cases")
