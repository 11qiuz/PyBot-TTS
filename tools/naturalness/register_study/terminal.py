"""W8a. Test natural versus synthesized releases with and without stable pitch detection."""

from __future__ import annotations
import argparse
import numpy as np
from scipy.signal import lfilter, iirpeak
from ..c0_dynamics.control import stream, clean
from ..c0_dynamics.corpus import save, read
from ..c0_dynamics.render import speech
from . import corpus, body, stats, tailmeter, open_controls, pulse_test
from .freeze import lock

NAME = "terminal"
ROOT = corpus.CACHE / NAME
ARMS = ("ref", "c0", "base", "recent")
KEYS = ("level", "valid", "repeat", "slow", "concentrated", "bass", "air")
MAIN = tuple(("recent", "ref", "delta_" + k) for k in KEYS) + tuple(
    ("recent", "ref", k)
    for k in ("end_level", "tight_end_level", "loose_end_level", "end_extended", "end_short")
)


def selected():
    return [r for r in corpus.rows() if r["sp"] in ("welt", "ssb0073") and r["part"] != "eval"]


def verify(record=False):
    return lock(
        NAME,
        {"a": pulse_test.verify()},
        ("tailmeter", "terminal", "accents", "lingual", "retime", "rime_case"),
        record=record,
        observed=ROOT.exists(),
        extras=(
            corpus.DOCS / "accents-open.json",
            corpus.DOCS / "rime-case.json",
            *(lingual_path(r) for r in corpus.rows(sp="welt")),
            *(open_controls.path(r) for r in selected()),
        ),
    )


def lingual_path(r):
    from .lingual import path

    return path(r)


def fixture():
    rng = np.random.default_rng(600)
    noise = rng.normal(size=48000)
    for key in (100, 73, 55, 45, 0, -1):
        h = np.zeros_like(noise)
        if key == -1:
            h = noise.copy()
        elif key:
            h[np.rint(np.arange(110, len(h) - 2, 24000 / key)).astype(int)] = 1.0
        else:
            # Irregular closure spacing, not a low but periodic oscillator.
            idx = np.cumsum(rng.integers(260, 520, 220))
            h[idx[idx < len(h)]] = 1.0
        y = sum(lfilter(*iirpeak(f, q, fs=24000), h) for f, q in ((360, 4), (1200, 10), (2450, 16)))
        yield key, (y / y.std() + 0.025 * noise) * 0.03


def check():
    d = {str(k): tailmeter.describe(tailmeter.observations(y)) for k, y in fixture()}
    if not all(d[k]["inner_slow"] > 0.9 for k in ("45", "55")) or not all(
        d[k]["inner_slow"] < 0.05 for k in ("73", "100")
    ):
        raise ValueError("Period extension failed")
    if d["0"]["inner_concentrated"] < d["-1"]["inner_concentrated"] + 0.5:
        raise ValueError("Burst control failed")
    return d


def one(job):
    r, tag, report = job
    if r not in selected():
        raise ValueError("Outside open study")
    p = ROOT / (r["uid"] + ".json")
    if not p.exists() and not report:
        c = corpus.load(r, True)
        s = r["seed"]
        a = body.infer(c, s, r["sp"])
        b = speech(c, s)
        t = open_controls.load(r)
        rec = tailmeter.observations(corpus.reference(r))
        waves = [rec, *(tailmeter.observations(y) for y in (speech(t, s), b, a))]
        scores = {k: tailmeter.compare(rec, y) for k, y in zip(ARMS, waves, strict=True)}
        save(
            p,
            dict(
                sp=r["sp"],
                part=r["part"],
                uid=r["uid"],
                version=tag,
                source=r["source"],
                scores=scores,
            ),
        )
    z = read(p)
    if (z["uid"], z["source"], z["version"]) != (r["uid"], r["source"], tag):
        raise ValueError("Stale terminal study")
    clean()
    return z


def run(tag, workers, report):
    tests = check()
    data = list(stream(one, [(r, tag, report) for r in selected()], workers))
    for sp in ("welt", "ssb0073"):
        rows = [d for d in data if d["sp"] == sp]
        main = MAIN if sp == "welt" else ()
        extras = [
            (arm, "ref", k)
            for arm in ARMS[1:]
            for k in rows[0]["scores"]["ref"]
            if k.startswith(("end_", "delta_", "before_", "inner_")) and (arm, "ref", k) not in main
        ]
        out = stats.describe(rows, main, extras)
        out.update(version=tag, controls=tests)
        stats.export(NAME + "_" + sp, rows, out)
        for a, d in out["means"].items():
            print(sp, a, *[round(d["end_" + k], 3) for k in KEYS])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("record", "verify", "run", "report"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    tag = verify(a.task == "record")
    print(tag, flush=True)
    if a.task in ("run", "report"):
        run(tag, a.workers, a.task == "report")
