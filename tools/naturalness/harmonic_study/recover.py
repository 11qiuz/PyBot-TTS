"""W42c. Separate proper-timed line contrast from the suppression of random airflow."""

from __future__ import annotations
from functools import lru_cache
import argparse
import numpy as np
from ..c0_dynamics.public import pcm_hash
from ..c0_dynamics.excitation import prepare
from ..c0_dynamics.corpus import read
from ..register_study import corpus, extended, open_controls, ridges as rd, ridge_study, stats
from . import study as st, mixture as m, factorial as fa, structure as sh, persistence as ps

NAME = "recover"
ARMS = ("plan", "boost", "clear", "both", "wrong", "bare", "c0")
PAIRS = (("clear", "plan"), ("boost", "plan"), ("both", "clear"), ("both", "wrong"))
MAIN = (
    "c0_error_middle_bend_shared",
    "middle_bend_air",
    "mic_error_middle_50_ms",
    "mic_error_middle_valley",
    "mic_error_middle_bend",
)
EXTRA = (
    "middle_bend_shared",
    "middle_bend_fraction",
    "middle_speed_shared",
    "middle_speed_air",
    "middle_50_ms",
    "middle_50_corr",
    "middle_valley",
    "middle_speed",
    "mic_error_middle_speed",
    "mic_error_middle_50_corr",
    "mic_error_middle_20_ms",
    "mic_error_middle_50_step",
    "low_bend_shared",
    "low_bend_fraction",
    "mic_error_low_bend",
    "mic_error_low_50_ms",
    "mic_error_low_valley",
    "c0_error_low_bend_shared",
    "wide_middle_bend_shared",
    "c0_error_wide_middle_bend_shared",
    "wide_middle_bend_fraction",
    "power_air",
)
PRIMARY = tuple((a, b, k) for a, b in PAIRS for k in MAIN)
SECOND = tuple(
    (a, b, k)
    for a, b in (*PAIRS, ("both", "plan"), ("bare", "clear"), ("both", "boost"))
    for k in MAIN + EXTRA
    if (a, b, k) not in PRIMARY
)


def tag(record=False):
    return st.lock(
        NAME,
        ("mixture", "structure", "factorial", "persistence", "recover"),
        record,
        (st.DOCS / "factorial.json", st.DOCS / "factorial-lock.json"),
    )


@lru_cache(maxsize=1)
def previous():
    return read(st.DOCS / "factorial.json")["pcm"]


def generation(a):
    d = sh.boost(a.plan)
    less = sh.soft_air(a)
    yield "plan", a.plan
    yield "boost", sh.apply(a.plan, d)
    yield "clear", less
    yield "both", sh.apply(less, d)
    yield "wrong", sh.apply(less, sh.wrong_time(a.plan.control, d))
    yield "bare", m.select(a, "0100")


def reference(r):
    """Measurement branch only. No inputs flow from this function to text generation."""
    if r not in st.panel():
        raise ValueError("Wrong subset")
    v = open_controls.load(r) if r["part"] == "probe" else extended.labels(r)
    src = prepare(v, r["seed"])
    d = rd.sites(src.control)
    mic = corpus.reference(r)
    result = ps.stable([mic], d, True)
    for other, prefix in ((False, ""), (True, "wide_")):
        obs = rd.statistics(rd.readout(mic, d, True, other), d)
        result.update({prefix + k: y for k, y in obs.items()})
    core = rd.pf.build(src, "base")
    waves = [rd.pf.render(x) for x in rd.replace_air(core, "base")]
    hashes = [pcm_hash(y) for y in waves]
    if hashes != fa.anchors()[r["uid"]]["c0"]:
        raise ValueError("Different C0 reference")
    c0 = {
        **rd.gain(src, d),
        **ridge_study.meters(waves, d),
        **fa.band_power(src, d),
        **ps.stable(waves, d),
    }
    return hashes, c0, result


def relative(scores, c0, mic):
    for data in scores.values():
        for prefix, target in (("mic_", mic), ("c0_", c0)):
            for k, v in target.items():
                if k.endswith("_pairs"):
                    continue
                data[prefix + "error_" + k] = abs(data[k] - v)
                if prefix == "mic_":
                    data["mic_" + k] = v


def compare(r):
    a = m.setup(*st.utterance(r))
    d = rd.sites(a.plan.control)
    scores = {}
    pcm = {}
    for key, src in generation(a):
        pcm[key], obs, ys = fa.simulate(src, d)
        known = {"plan": "1111", "bare": "0100"}.get(key)
        if known and pcm[key] != previous()[r["uid"]][known]:
            raise ValueError("Changed plan")
        scores[key] = {**obs, **ps.stable(ys, d)}
    pcm["c0"], anchor, mic = reference(r)
    scores["c0"] = anchor.copy()
    relative(scores, anchor, mic)
    for key, base in (("both", "clear"), ("boost", "plan"), ("wrong", "clear")):
        if not np.isclose(scores[key]["power_air"], scores[base]["power_air"], atol=1.0e-10):
            raise ValueError("Unexpected total airflow power change")
    if tuple(scores) != ARMS:
        raise ValueError("Missing system")
    return dict(scores=scores, pcm=pcm)


def summary(rows):
    return stats.describe(rows, PRIMARY, SECOND)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("record", "verify", "run", "report"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    t = tag(a.task == "record")
    print(t, flush=True)
    if a.task in ("run", "report"):
        out = st.run(NAME, t, compare, summary, a.workers, a.task == "report")
        for g, v in out.items():
            print(g, *MAIN)
            for arm in ARMS:
                print(arm, *[round(v["means"][arm][k], 4) for k in MAIN])


if __name__ == "__main__":
    main()
