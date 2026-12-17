"""W8b. Held-out release comparisons use endpoints and syllable landmarks independently."""

from __future__ import annotations
import argparse
import numpy as np
from ..c0_dynamics.control import analyse, clean, stream
from ..c0_dynamics.corpus import read, save
from ..c0_dynamics.public import pcm_hash
from . import (
    release,
    terminal,
    lingual,
    corpus,
    accents,
    stats,
    source,
    open_controls,
    tailmeter,
    readout,
    calibrate,
    cadence,
)
from .freeze import lock

NAME = "release_test"
ROOT = corpus.CACHE / NAME
PRIMARY = (
    ("joint", "w3", "err_end_level"),
    ("joint", "w3", "err_delta_level"),
    ("joint", "w3", "err_end_bass"),
    ("joint", "w3", "err_end_repeat"),
    ("joint", "w3", "bands_level"),
    ("joint", "w3", "events_level"),
    ("joint", "early", "bands_level"),
    ("joint", "twin", "err_end_bass"),
    ("joint", "twin", "err_end_repeat"),
    ("joint", "twin", "err_end_concentrated"),
    ("joint", "stiff", "err_end_repeat"),
    ("joint", "twin", "fixed_bass"),
    ("joint", "twin", "fixed_repeat"),
    ("joint", "twin", "bands_bass"),
)


def verify(record=False):
    return lock(
        NAME,
        {"a": terminal.verify()},
        ("release", "release_test"),
        record=record,
        observed=ROOT.exists(),
        extras=(release.PROFILE,),
    )


def produce(r):
    s = r["seed"]
    c = corpus.load(r, True)
    w, b = lingual.load(r)
    u, z, spans, p = release.parts(c, w, b, s)
    result = {}
    for mode in release.MODES:
        g = release.envelope(w, spans, len(u.voiced), p, mode == "early")
        y = source.render(release.adjust(z, g, p, mode)).normalized
        if len(y) != u.n_samples or not np.isfinite(y).all() or np.max(abs(y)) >= 1:
            raise ValueError("Bad rendering")
        result[mode] = y
    return w, spans, u, result


def internal(w, spans, c, waves, t, ref):
    # All voiced/unvoiced supports used for the pitch-independent acoustic
    # measures here are frozen to the W3 text control.
    stop = np.array(
        [k + 1 == len(w) or (bool(v["punctuation"]) and v["pause"] >= 35) for k, v in enumerate(w)]
    )
    if not stop.any():
        raise ValueError("Missing terminal syllable")
    obs = {m: accents.peaks(c, y, spans) for m, y in waves.items()}

    def vector(z, what):
        return np.array([x[what] for x in z], float)

    keys = ("level", "peak", "body", "bass", "tilt")
    result = {}
    for mode, h in obs.items():
        pk = vector(h, "peak")
        d = dict(
            ends=int(stop.sum()),
            min_peak=float(pk[stop].min()),
            lost=int(np.sum((pk < -18.0) & stop)),
            risk=int(np.sum((pk < -18.0) & stop & (vector(obs["w3"], "peak") >= -18.0)))
            / int(stop.sum()),
        )
        result[mode] = d
    for name in ("bands", "events"):
        where, _ = accents.align(t, c, spans, name)
        expected = accents.peaks(t, ref, where, True)
        for k in keys:
            x = vector(expected, k)
            for mode, z in obs.items():
                y = vector(z, k)
                result[mode][name + "_" + k] = float(np.mean(np.abs((x - y)[stop])))
                if len(w) > stop.sum():
                    result[mode][name + "_other_" + k] = float(np.mean(np.abs((x - y)[~stop])))
                else:
                    raise ValueError("No inner syllables")
    return result


def fixed_centers(ref, base, obs):
    # Fix the original end time even if the last syllable has fallen under threshold.
    a, i, f = ref
    b, j, g = base
    _, idx, h = obs
    if not np.array_equal(idx, j):
        raise ValueError("Length change")
    left = tailmeter.locations(a, i, 29)["end"]
    right = tailmeter.locations(b, j, 29)["end"]
    return {"fixed_" + k: float(abs(np.mean(f[k][left]) - np.mean(h[k][right]))) for k in f}


def evaluate(r, w, spans, c, waves):
    ref = corpus.reference(r)
    t = open_controls.load(r) if r["part"] == "probe" else analyse(ref)
    d = internal(w, spans, c, waves, t, ref)
    a = tailmeter.observations(ref)
    b = tailmeter.observations(waves["w3"])
    hz = calibrate.load("welt").hz
    target = readout.observe(ref, hz)
    baseline = readout.track(waves["w3"], hz)

    def endpoint(curve):
        return np.flatnonzero(curve >= -29)[-1]

    for mode, y in waves.items():
        obs = b if mode == "w3" else tailmeter.observations(y)
        q = d[mode]
        q.update(fixed_centers(a, b, obs))
        q.update(
            {
                "all_" + k: v
                for k, v in readout.compare(target, readout.observe(y, hz, baseline)).items()
            }
        )
        tail = tailmeter.compare(a, obs)
        q.update(
            {
                k: v
                for k, v in tail.items()
                if k.startswith(
                    (
                        "end_",
                        "delta_",
                        "err_delta_",
                        "err_end_",
                        "tight_err_end_",
                        "loose_err_end_",
                        "before_",
                    )
                )
            }
        )
        q["cut_ms"] = float((endpoint(b[0]) - endpoint(obs[0])) * cadence.STEP * 1.0e3)
        if not np.isfinite(list(q.values())).all():
            raise ValueError("Nonfinite readings")
    return d


def measure(r, tag):
    if r["part"] not in ("probe", "eval") or r["sp"] != "welt":
        raise ValueError("Other study")
    w, s, c, waves = produce(r)
    hashes = {k: pcm_hash(y) for k, y in waves.items()}
    scores = evaluate(r, w, s, c, waves)
    clean()
    return dict(
        sp=r["sp"],
        part=r["part"],
        uid=r["uid"],
        version=tag,
        source=r["source"],
        scores=scores,
        hashes=hashes,
    )


def one(job):
    r, tag, report, root = job
    p = root / (r["uid"] + ".json")
    if not p.exists() and not report:
        save(p, measure(r, tag))
    z = read(p)
    if (z["version"], z["uid"], z["source"], z["part"]) != (tag, r["uid"], r["source"], r["part"]):
        raise ValueError("Stale evaluation")
    return z


def run(tag, workers, report, part="probe", name=NAME):
    if part == "eval" and name == NAME:
        raise ValueError("Independent registration required")
    data = []
    for z in stream(
        one, [(r, tag, report, corpus.CACHE / name) for r in corpus.rows(part, "welt")], workers
    ):
        print(z["uid"], flush=True)
        data.append(z)
    extra = [
        ("joint", a, k)
        for a in release.MODES
        if a != "joint"
        for k in data[0]["scores"]["w3"]
        if ("joint", a, k) not in PRIMARY
    ]
    out = stats.describe(data, PRIMARY, extra)
    out.update(version=tag, pcm={z["uid"]: z["hashes"] for z in data})
    stats.export(name, data, out)
    for a, b, k in PRIMARY:
        z = out["contrasts"][a + "-" + b][k]
        print(a, b, k, *[round(z[j], 3) for j in ("mean", "lo", "hi", "negative")])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("record", "verify", "run", "report"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    tag = verify(a.task == "record")
    print(tag, flush=True)
    if a.task in ("run", "report"):
        run(tag, a.workers, a.task == "report")
