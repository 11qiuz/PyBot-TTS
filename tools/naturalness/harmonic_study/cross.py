"""W43b. Should temporal contrast depend on harmonic order?"""

from __future__ import annotations
from functools import lru_cache
import argparse
import numpy as np
from ..c0_dynamics.corpus import read, fingerprint
from ..c0_dynamics.public import pcm_hash
from ..register_study import stats, ridges as rd
from . import (
    study as st,
    mixture as m,
    factorial as fa,
    structure as sh,
    persistence as ps,
    tempo,
    checks,
)

NAME = "cross"
ARMS = ("plan", "mild", "fast", "split", "inverse", "mix")
MAIN = (
    "mic_error_middle_speed",
    "mic_error_middle_50_ms",
    "mic_error_low_50_ms",
    "c0_error_middle_bend_shared",
    "c0_error_low_bend_shared",
)
PAIRS = (("split", "fast"), ("split", "mild"), ("split", "inverse"))
GUARD = ("vowel", "vowel_step", "onset", "thickness", "thickness_step", "loud", "tail")
METRICS = (
    *MAIN,
    "middle_bend_shared",
    "low_bend_shared",
    "middle_bend_fraction",
    "low_bend_fraction",
    "middle_speed",
    "middle_50_ms",
    "low_50_ms",
    "mic_error_middle_bend",
    "mic_error_middle_valley",
    "mic_error_middle_20_ms",
    "mic_error_low_bend",
    "mic_error_low_valley",
    "mic_error_middle_50_corr",
    "power_air",
)
PRIMARY = tuple((a, b, k) for a, b in PAIRS for k in MAIN) + tuple(
    (a, "plan", k) for a in ("split", "mix") for k in GUARD
)


def tag(record=False):
    return st.lock(
        NAME,
        (
            "mixture",
            "structure",
            "factorial",
            "persistence",
            "recover",
            "tempo",
            "checks",
            "cross",
        ),
        record,
        (st.DOCS / "recover.json", st.DOCS / "tempo.json", st.DOCS / "tempo-lock.json"),
    )


@lru_cache(maxsize=1)
def prior():
    return read(st.DOCS / "tempo.json")


def previous(r):
    path = st.CACHE / "tempo" / (r["uid"] + ".json")
    if fingerprint(path) != prior()["cases"][r["uid"]]:
        raise ValueError("Different parent observations")
    return read(path)


def combine(moves, reverse=False):
    lo, hi = moves["mild"], moves["fast"]
    if reverse:
        lo, hi = hi, lo
    z = hi.copy()
    z[:, :5] = lo[:, :5]
    for a, b in sh.BANDS:
        if not np.isclose(
            np.linalg.norm(z[:, a:b]), np.linalg.norm(lo[:, a:b]), rtol=1.0e-6, atol=1.0e-10
        ):
            raise ValueError("Different magnitude of control")
    return z


def create(a, which="split"):
    if which == "plan":
        return a.plan
    moves = tempo.moves(a.plan)
    if which in ("mild", "fast"):
        adjust = moves[which]
    elif which in ("split", "inverse", "mix"):
        adjust = combine(moves, which == "inverse")
    else:
        raise ValueError("Unknown source")
    return sh.apply(sh.soft_air(a, amount=0.67 if which == "mix" else 1.0), adjust)


def compare(r):
    old = previous(r)
    info = st.utterance(r)
    a = m.setup(*info)
    d = rd.sites(a.plan.control)
    generated = {}
    scores = {}
    pcm = {}
    for key in ARMS:
        src = create(a, key)
        if key in old["scores"]:
            y = rd.pf.render(rd.pf.build(src, "bands"))
            if pcm_hash(y) != old["pcm"][key][0]:
                raise ValueError("Different released voice")
            pcm[key] = old["pcm"][key]
            scores[key] = old["scores"][key]
        else:
            pcm[key], obs, ys = fa.simulate(src, d)
            scores[key] = {**obs, **ps.stable(ys, d)}
            y = ys[0]
        generated[key] = y
    tempo.augment({k: scores[k] for k in ("split", "inverse", "mix")}, old)
    words = a.words
    t = a.stage.t
    refs = [checks.reference(r, info, z) for z in (False, True)]
    stop = {}
    for key, y in generated.items():
        scores[key] = {k: scores[key][k] for k in METRICS}
        for alt, prefix in ((False, ""), (True, "alt_")):
            z = checks.word_test(y, a.plan.control, words, t, refs[int(alt)], alt)
            scores[key].update({prefix + k: v for k, v in z.items()})
        if r["uid"] == "welt_probe_02":
            stop[key] = checks.tian(y, words, t)
    return dict(pcm=pcm, scores=scores, tian=stop)


def summary(rows):
    alt = tuple(
        (a, b, k)
        for a, b in (*PAIRS, ("split", "plan"), ("mix", "plan"), ("mix", "split"))
        for k in rows[0]["scores"]["plan"]
        if (a, b, k) not in PRIMARY
    )
    return {
        **stats.describe(rows, PRIMARY, alt),
        "tian": {z["uid"]: z["tian"] for z in rows if z["tian"]},
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("record", "verify", "run", "report"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    t = tag(a.task == "record")
    print(t, flush=True)
    if a.task in ("run", "report"):
        result = st.run(NAME, t, compare, summary, a.workers, a.task == "report")
        for g, v in result.items():
            print(g, *MAIN, *GUARD)
            for arm, data in v["means"].items():
                print(arm, *[round(data[k], 4) for k in (*MAIN, *GUARD)])


if __name__ == "__main__":
    main()
