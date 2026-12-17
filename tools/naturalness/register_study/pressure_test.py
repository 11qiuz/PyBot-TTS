"""W6. Intensity error budget and a symmetric pitch perturbation, open records only."""

from __future__ import annotations
import argparse
import numpy as np
from ..c0_dynamics.control import stream, clean
from ..c0_dynamics.corpus import save, read
from ..c0_dynamics import power
from . import (
    source,
    pressure,
    body,
    corpus,
    open_controls,
    stats,
    oracle,
    axis_test,
    axis_fit,
    direct,
    reader,
    calibrate,
    register,
)
from .freeze import lock

NAME = "pressure_test"
ROOT = corpus.CACHE / NAME
ARMS = ("c0", "base", "w3", "axis", "moving")


def verify(record=False):
    return lock(
        NAME,
        {"parent": axis_test.verify()},
        ("pressure", "pressure_test"),
        record=record,
        observed=ROOT.exists(),
        extras=(corpus.HERE.parent / "c0_dynamics" / "power.py",),
    )


def systems(r):
    s = r["seed"]
    t = open_controls.load(r)
    yield "c0", t, source.prepare(t, s)
    c = corpus.load(r, True)
    yield "base", c, source.prepare(c, s)
    z = body.control(c, "welt")
    yield "w3", z, body.excitation(z, s, "welt")
    u = direct.baseline(reader.load(r))
    for k in ("axis", "moving"):
        d = direct.transform(u, axis_fit.load(), k)
        yield k, d, register.apply(source.prepare(d, s), calibrate.load("welt"))


def compare(r):
    data = {}
    for k, u, a in systems(r):
        p = pressure.track(u, a)
        if k in ("c0", "base"):
            old = power.estimate(u).full
            new = pressure.db(pressure.predict(a)["comb"])
            if not np.allclose(old[u.voiced], new[u.voiced], atol=0.01):
                raise ValueError("Prediction implementation changed")
        p.update(pressure.bound(u, a))
        data[k] = p
    clean()
    return data


def one(job):
    r, tag, report = job
    if r not in oracle.selected():
        raise ValueError("No evaluation records")
    p = ROOT / (r["uid"] + ".json")
    if not p.exists() and not report:
        save(
            p,
            dict(
                uid=r["uid"],
                sp=r["sp"],
                part=r["part"],
                version=tag,
                source=r["source"],
                scores=compare(r),
            ),
        )
    z = read(p)
    if (z["uid"], z["version"], z["source"]) != (r["uid"], tag, r["source"]):
        raise ValueError("Stale pressure study")
    return z


def run(tag, workers, report):
    data = []
    for q in stream(one, [(r, tag, report) for r in oracle.selected()], workers):
        print(q["uid"], flush=True)
        data.append(q)
    primary = tuple(
        (a, "c0", k)
        for a in ("base", "w3", "axis", "moving")
        for k in ("gap", "measured", "sd_comb")
    )
    out = stats.describe(data, primary)
    out["version"] = tag
    out["within"] = {}
    for a in ARMS:
        key = (
            "delta_error",
            "fraction_comb",
            "fraction_lf",
            "fraction_pre",
            "fraction_polish",
            "fraction_hp",
            "fraction_output",
        )
        out["within"][a] = {
            k: stats.summarize(
                [r["scores"][a][k] for r in data],
                tuple(out["strata"].values()),
                len(ARMS) if k == "delta_error" else 1,
            )
            for k in key
        }
        print(
            a,
            *[
                round(out["means"][a][k], 3)
                for k in (
                    "gap",
                    "sd_comb",
                    "fraction_comb",
                    "measured",
                    "error_comb",
                    "error_continuous",
                )
            ],
        )
    stats.export(NAME, data, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("record", "verify", "run", "report"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    tag = verify(a.task == "record")
    print(tag, flush=True)
    if a.task in ("run", "report"):
        run(tag, a.workers, a.task == "report")
