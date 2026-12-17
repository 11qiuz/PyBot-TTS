"""W2. Retime text controls, and measure open articulation and pauses as separate quantities."""

from __future__ import annotations

import argparse
import json
import numpy as np
from ..c0_dynamics.control import analyse, stream, clean
from ..c0_dynamics.corpus import fingerprint, digest, save, read
from ..c0_dynamics.render import speech
from . import cadence, corpus, stats

LABELS = ("ref", "c0", *cadence.ARMS)


def compare(ref, actual):
    out = dict(actual)
    for k, v in actual.items():
        out["err_" + k] = abs(v - ref[k])
    for prefix in ("", "shallow_", "deep_"):
        out[prefix + "allocation"] = (
            out["err_" + prefix + "open_time"] + out["err_" + prefix + "pause_time"]
        )
    return out


def one(r, tag):
    if r["part"] not in ("probe", "eval") or r["sp"] not in cadence.VOICES:
        raise ValueError("Unregistered sample")
    c = corpus.load(r, True)
    rate = cadence.load(r["sp"])
    commands = {a: cadence.transform(c, rate, a) for a in cadence.ARMS}
    if commands["uniform"].n_samples != commands["both"].n_samples:
        raise ValueError("Different total times")
    synth = {k: speech(ctrl, r["seed"]) for k, ctrl in commands.items()}
    if not np.array_equal(synth["original"], speech(c, r["seed"])):
        raise ValueError("Invalid identity")
    ref = corpus.reference(r)
    z = cadence.measures(ref)
    synth["c0"] = speech(analyse(ref), r["seed"])
    synth["ref"] = ref
    scores = {a: compare(z, cadence.measures(synth[a])) for a in LABELS}
    clean()
    return dict(
        sp=r["sp"], uid=r["uid"], part=r["part"], version=tag, source=r["source"], scores=scores
    )


def describe(records, main=()):
    pairs = [("both", k) for k in ("tempo", "pauses", "original", "uniform")] + [
        ("original", "ref"),
        ("c0", "ref"),
    ]
    more = [
        (a, b, k) for a, b in pairs for k in records[0]["scores"]["ref"] if (a, b, k) not in main
    ]
    return stats.describe(records, main, more)


def dev(job):
    r, tag = job
    if r["part"] != "probe":
        raise ValueError("Expected probe")
    p = corpus.CACHE / "pace" / tag / (r["uid"] + ".json")
    if not p.exists():
        save(p, one(r, tag))
    z = read(p)
    if z["version"] != tag or z["uid"] != r["uid"] or z["source"] != r["source"]:
        raise ValueError("Stale probe")
    return z


def run(workers):
    files = [corpus.HERE / (k + ".py") for k in ("cadence", "pacing", "stats", "corpus")]
    files.extend(cadence.path(sp) for sp in cadence.VOICES)
    tag = digest(json.dumps([fingerprint(p) for p in files]))
    rows = [(r, tag) for sp in cadence.VOICES for r in corpus.rows("probe", sp)]
    records = []
    for z in stream(dev, rows, workers):
        records.append(z)
        print(z["uid"], flush=True)
    out = {s: describe([r for r in records if r["sp"] == s]) for s in cadence.VOICES}
    stats.export("tempo_probe", records, dict(version=tag, speakers=out))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=1)
    run(p.parse_args().workers)
