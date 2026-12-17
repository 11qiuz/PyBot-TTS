"""W42b. Full factorial on the allocation of energy to generated airflow."""

from __future__ import annotations
import argparse
from itertools import combinations
from functools import lru_cache
from math import comb
import numpy as np

from ..c0_dynamics.corpus import read
from ..c0_dynamics.public import pcm_hash
from ..register_study import ridges as rd, ridge_study, stats
from . import study as st, mixture as m

NAME = "factorial"
PRIMARY = ("middle_bend_air", "middle_bend_shared", "middle_bend_fraction", "low_bend_fraction")
OTHER = (
    "source_middle_bend",
    "middle_bend",
    "middle_speed_fraction",
    "wide_middle_bend_fraction",
    "wide_middle_speed_fraction",
    "low_bend_air",
    "low_bend_shared",
    "middle_balance",
    "low_balance",
    "high_bend_fraction",
    "high_bend_shared",
    "middle_speed_shared",
    "power_air",
    "power_air_middle",
    "power_air_low",
    "low_bend",
    "wide_low_bend_fraction",
)
ARMS = m.ARMS


def tag(record=False):
    return st.lock(NAME, ("mixture", "factorial"), record)


@lru_cache(maxsize=1)
def anchors():
    return read(st.RIDGE)["pcm"]


def band_power(src, d):
    """Quasi-static radiated power, separate from the variance of a nonlinear observable."""
    from ..register_study import channels, pressure
    from ..c0_dynamics.excitation import HZ
    from ..c0_dynamics.control import DB, SR

    h, _ = rd.command(src, d)
    p = (2 * d.f[:, None] / SR) * h**2
    g = np.exp(-DB * channels.loss(src, np.clip(HZ, 1.0, SR / 2 - 0.1)))
    g[0] = 0.0
    n = (g * src.magnitude_n[d.row]) ** 2
    all_power = m.power(src)[d.row]
    out = {"power_air": float(np.mean(pressure.integral(n) / all_power.clip(min=1.0e-30)))}
    for key, (lo, hi) in rd.SLOTS.items():
        harm = (p * ((d.hz >= lo) & (d.hz < hi))).sum(1)
        air = pressure.integral(n * ((HZ >= lo) & (HZ < hi)))
        out["power_air_" + key] = float(np.mean(air / (harm + air).clip(min=1.0e-30)))
    return out


def simulate(src, d=None):
    if d is None:
        d = rd.sites(src.control)
    engine = rd.pf.build(src, "bands")
    ys = [rd.pf.render(x) for x in rd.replace_air(engine, "bands")]
    hashes = [pcm_hash(y) for y in ys]
    if len(set(hashes)) != 3:
        raise ValueError("Repeated waveform")
    scores = {**rd.gain(src, d), **ridge_study.meters(ys, d), **band_power(src, d)}
    return hashes, scores, ys


def compare(r):
    a = m.setup(*st.utterance(r))
    d = rd.sites(a.plan.control)
    pcm = {}
    scores = {}
    known = anchors()[r["uid"]]
    for arm in ARMS:
        src = m.select(a, arm)
        hashes, obs, _ = simulate(src, d)
        key = {m.FULL: "plan", m.DRY: "dry"}.get(arm)
        if key and hashes != known[key]:
            raise ValueError(("Unexpected waveform", r["uid"], key))
        pcm[arm] = hashes
        scores[arm] = obs
    return dict(pcm=pcm, scores=scores)


def flip(k, i):
    if k[i] != "0":
        raise ValueError("Not a rising edge")
    return k[:i] + "1" + k[i + 1 :]


def split(x):
    """Average marginal across all 24 orders. Also show departures from additivity."""
    if set(x) != set(ARMS):
        raise ValueError("Incomplete design")
    out = {"total": x[m.FULL] - x[m.BARE]}
    parts = []
    for i, label in enumerate(m.KEYS):
        z = {k: x[flip(k, i)] - x[k] for k in ARMS if k[i] == "0"}
        value = sum(v / (4 * comb(3, k.count("1"))) for k, v in z.items())
        parts.append(value)
        out.update(
            {
                label: value,
                "last_" + label: z[m.FULL[:i] + "0" + m.FULL[i + 1 :]],
                "first_" + label: z[m.BARE],
            }
        )
    if not np.allclose(sum(parts), out["total"], rtol=1.0e-10, atol=1.0e-10):
        raise ValueError("Non-telescoping contributions")
    for i, j in combinations(range(4), 2):
        d = [
            x[flip(flip(k, i), j)] - x[flip(k, i)] - x[flip(k, j)] + x[k]
            for k in ARMS
            if k[i] == k[j] == "0"
        ]
        out[m.KEYS[i] + "_" + m.KEYS[j]] = np.mean(d, axis=0)
    return out


def describe(rows):
    z = stats.describe(rows, ())
    effects = {}
    for key in PRIMARY + OTHER:
        x = {k: np.array([r["scores"][k][key] for r in rows]) for k in ARMS}
        effects[key] = {
            label: st.paired(
                rows, d, 5 * len(PRIMARY) if key in PRIMARY and label in (*m.KEYS, "total") else 1
            )
            for label, d in split(x).items()
        }
    z.update(effects=effects)
    return z


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("record", "verify", "run", "report"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    t = tag(a.task == "record")
    print(t, flush=True)
    if a.task in ("run", "report"):
        out = st.run(NAME, t, compare, describe, a.workers, a.task == "report")
        for g, v in out.items():
            for k in PRIMARY:
                print(g, k, {x: round(v["effects"][k][x]["mean"], 4) for x in ("total", *m.KEYS)})


if __name__ == "__main__":
    main()
