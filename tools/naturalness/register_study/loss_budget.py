"""W14b. Identify first-harmonic changes before and after the register calibration."""

from __future__ import annotations
import argparse
from dataclasses import replace
import numpy as np
from ..c0_dynamics.control import stream, clean
from ..c0_dynamics.public import pcm_hash
from ..c0_dynamics.corpus import read, save
from . import (
    corpus,
    body,
    partials,
    pressure,
    source,
    partial_test,
    oracle,
    channels,
    readout,
    stats,
    comparison,
)
from .freeze import lock

NAME = "loss_budget"
ROOT = corpus.CACHE / NAME
FIELDS = ("rate", "envelope", "gain", "profile", "voice_hp", "room_hp", "outside", "grid", "pulse")
PAIRS = (
    ("filter", "late"),
    ("early", "late"),
    ("early", "filter"),
    ("early", "condition"),
    ("condition", "late"),
)
MAIN = tuple((a, b, k) for a, b in PAIRS for k in ("one", "bass"))


def verify(record=False):
    return lock(
        NAME, {"a": partial_test.verify()}, ("loss_budget",), record=record, observed=ROOT.exists()
    )


def layers(c, m, a, idx):
    f = a.control.f0_hz[idx]

    def sample(h):
        u = f / partials.STEP
        j = u.astype(int)
        v = h[idx, j] * (1.0 + j - u) + h[idx, j + 1] * (u - j)
        return 2 * pressure.db(v)

    x = sample(np.exp(c.log_env))
    y = sample(m.magnitude_h)
    z = sample(a.magnitude_h)
    hp = channels.filter_db(f, a.highpass, 4)
    room = channels.filter_db(f, a.cfg.room_air_hpf_hz, 2)
    p = partials.partition(a)
    w = source.render(a)
    d = partial_test.view(w.total, idx, f)
    result = dict(
        rate=pressure.db(f),
        envelope=x,
        gain=y - x,
        profile=z - y,
        voice_hp=-hp,
        room_hp=-room,
        outside=-pressure.db(p.rest[idx]),
        model=p.odds[idx, 0],
        one=d["one"],
        bass=d["bass"],
    )
    result["grid"] = result["model"] - sum(result[k] for k in FIELDS[:7])
    result["pulse"] = result["one"] - result["model"]
    return result, pcm_hash(w.normalized)


def compare(z, base):
    delta = {k: v - base[k] for k, v in z.items()}
    if not np.allclose(sum(delta[k] for k in FIELDS), delta["one"], atol=1e-8):
        raise ValueError("Loss balance changed")
    out = {k: float(np.mean(v)) for k, v in delta.items()}
    out.update(rms=readout.rms(delta["one"]), residual=readout.rms(delta["pulse"]))
    return out


def measure(r, tag):
    c = body.control(corpus.load(r, True), "welt")
    s = r["seed"]
    a = body.excitation(c, s, "welt")
    idx = np.flatnonzero(pressure.active(c))[::2]
    m = source.prepare(c, s)
    ref, pcm = layers(c, m, a, idx)
    check = read(partial_test.ROOT / (r["uid"] + ".json"))["hashes"]
    if check["w3"] != pcm:
        raise ValueError("Changed W3 anchor")
    hashes = {"w3": pcm}
    tbl = {}
    for kind, t in partial_test.INTERVALS.items():
        u = c.copy()
        v = u.voiced
        u.f0_hz[v] = np.maximum(55.5, c.f0_hz[v] * np.exp2(t / 12.0))
        early = body.excitation(u, s, "welt")
        late = pressure.detune(a, t)
        b = source.prepare(u, s)
        arms = dict(
            late=(m, late),
            filter=(m, replace(late, highpass=early.highpass)),
            condition=(b, replace(early, highpass=late.highpass)),
            early=(b, early),
        )
        q = {}
        for k, (raw, h) in arms.items():
            result, key = layers(c, raw, h, idx)
            if k == "late" and check[kind + "_raw"] != key:
                raise ValueError("Inconsistent intervention")
            hashes[kind + "_" + k] = key
            q[k] = compare(result, ref)
            q[k]["cut"] = float(h.highpass - a.highpass)
            q[k]["command_rms"] = readout.rms(
                12 * np.log2(h.control.f0_hz[v] / late.control.f0_hz[v])
            )
        tbl[kind] = q
    clean()
    return dict(
        uid=r["uid"],
        sp=r["sp"],
        part=r["part"],
        source=r["source"],
        version=tag,
        hashes=hashes,
        measures=tbl,
    )


def one(job):
    r, tag, report = job
    if r not in oracle.selected():
        raise ValueError("Open texts only")
    p = ROOT / (r["uid"] + ".json")
    if not report and not p.exists():
        save(p, measure(r, tag))
    z = read(p)
    if (r["uid"], r["part"], tag, r["source"]) != tuple(
        z[k] for k in ("uid", "part", "version", "source")
    ):
        raise ValueError("Stale result")
    return z


def run(tag, workers, report):
    records = []
    for z in stream(one, [(r, tag, report) for r in oracle.selected()], workers):
        records.append(z)
        print(NAME, z["uid"], flush=True)
    for k in partial_test.INTERVALS:
        rows = [dict(z, scores=z["measures"][k]) for z in records]
        out = comparison.describe(rows, MAIN if k == "down" else (), PAIRS)
        stats.export(NAME + "_" + k, rows, out)
        for name, q in out["means"].items():
            print(k, name, *[round(q[j], 3) for j in (*FIELDS, "one", "bass", "command_rms")])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("record", "verify", "run", "report"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    tag = verify(a.task == "record")
    print(tag, flush=True)
    if a.task in ("run", "report"):
        run(tag, a.workers, a.task == "report")
