"""W3. Check final, synthesized audio under same-time, same-energy alternatives."""

from __future__ import annotations
import argparse
import json
import numpy as np
from ..c0_dynamics.control import stream, clean
from ..c0_dynamics.corpus import digest, fingerprint, save, read
from ..c0_dynamics.public import pcm_hash
from ..c0_dynamics.render import speech
from . import (
    corpus,
    stats,
    readout,
    cadence,
    pacing,
    allocation,
    calibrate,
    register,
    states,
    source,
    body,
    hybrid,
)


def generate(c, seed, sp):
    pace = cadence.load(sp)
    p = calibrate.load(sp)
    w2 = cadence.transform(c, pace)
    u = body.control(c, sp)
    out = dict(base=speech(c, seed), w2=register.infer(w2, seed, p), protected=speech(u, seed))
    z = allocation.warp(c, pace, 0.0)
    if z.n_samples != w2.n_samples or any(
        not np.array_equal(getattr(z, k), getattr(w2, k)) for k in allocation.FIELDS
    ):
        raise ValueError("Duration allocation changed other controls")
    src = register.apply(source.prepare(u, seed), p)
    for mode in body.MODES:
        w = source.render(body.adjust(src, body.load(sp), mode))
        out[mode] = w.normalized
        if mode == "split":
            out["hybrid"] = hybrid.solve(u, seed, w)
    if any(len(v) != u.n_samples for k, v in out.items() if k != "base"):
        raise ValueError("Time match failed")
    return out


def metrics(y, hz, track=None):
    return states.summarize(y), cadence.measures(y), readout.observe(y, hz, track)


def compare(ref, z):
    d = readout.compare(ref[2], z[2])
    times = pacing.compare(ref[1], z[1])
    bands = states.compare(ref[0], z[0])
    if d.keys() & bands.keys():
        raise ValueError("Conflicting scores")
    d.update(bands)
    d.update({"time_" + k: v for k, v in times.items()})
    return d


def measure(r, tag):
    if r["part"] not in ("probe", "eval") or r["sp"] not in calibrate.SPEAKERS:
        raise ValueError("Not a validation speaker")
    sp, seed = r["sp"], r["seed"]
    c = corpus.load(r, True)
    hz = calibrate.load(sp).hz
    waves = generate(c, seed, sp)
    h = {k: pcm_hash(y) for k, y in waves.items()}
    track = readout.track(waves["plain"], hz)
    obs = {k: metrics(y, hz, None if k in ("base", "w2") else track) for k, y in waves.items()}
    ref = metrics(corpus.reference(r), hz)
    obs["ref"] = ref
    scores = {k: compare(ref, z) for k, z in obs.items()}
    clean()
    return dict(
        uid=r["uid"],
        sp=sp,
        source=r["source"],
        part=r["part"],
        scores=scores,
        hashes=h,
        version=tag,
    )


def describe(records, main=()):
    pairs = [("split", k) for k in ("base", "plain", "stationary", "opposite", "w2")] + [
        ("plain", "w2"),
        ("protected", "base"),
        ("hybrid", "split"),
        ("hybrid", "base"),
    ]
    keys = (
        "harmonic",
        "periodicity",
        "fixed_periodicity",
        "low_harmonic",
        "err_entire",
        "body_shape",
        "sub400",
        "spectrum",
        "high_bands",
        "low_bands",
        "v_bands",
        "uv_bands",
        "err_high_3500",
        "err_low_850",
        "time_allocation",
        "err_high_time",
        "err_v_time",
        "exposure",
        "voicing",
        "err_high_hf",
        "err_v_hf",
        "err_f50",
        "err_accepted",
    )
    extras = [(a, b, k) for a, b in pairs for k in keys if (a, b, k) not in main]
    return stats.describe(records, main, extras)


def inputs():
    names = (
        "corpus",
        "contrast",
        "cadence",
        "pacing",
        "states",
        "register",
        "allocation",
        "readout",
        "meter",
        "channels",
        "source",
        "stats",
        "body",
        "hybrid",
    )
    files = [corpus.HERE / (k + ".py") for k in names]
    files.extend(m.path(s) for m in (cadence, calibrate, body) for s in calibrate.SPEAKERS)
    return digest(json.dumps([fingerprint(p) for p in files]))


def dev(job):
    r, tag = job
    if r["part"] != "probe":
        raise ValueError("Only open probes")
    p = corpus.CACHE / "contrast" / tag / (r["uid"] + ".json")
    if not p.exists():
        save(p, measure(r, tag))
    z = read(p)
    if z["uid"] != r["uid"] or z["source"] != r["source"] or z["version"] != tag:
        raise ValueError("Stale contrast")
    return z


def run(workers):
    tag = inputs()
    todo = [(r, tag) for s in calibrate.SPEAKERS for r in corpus.rows("probe", s)]
    data = []
    for z in stream(dev, todo, workers):
        data.append(z)
        print(z["uid"], flush=True)
    out = {s: describe([r for r in data if r["sp"] == s]) for s in calibrate.SPEAKERS}
    stats.export("body_probe", data, dict(version=tag, speakers=out))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=1)
    run(p.parse_args().workers)
