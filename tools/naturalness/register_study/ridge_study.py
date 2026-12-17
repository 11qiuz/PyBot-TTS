"""W42a. Resolve the apparent reversal between harmonic plans and realized lines."""

from __future__ import annotations
import argparse
import numpy as np
from ..c0_dynamics.control import clean, stream
from ..c0_dynamics.corpus import read, save
from ..c0_dynamics.excitation import prepare
from ..c0_dynamics.public import pcm_hash
from . import (
    level_probe,
    level_audio,
    corpus,
    ridges as rd,
    stats,
    extended,
    matching,
    body,
    witness_test,
    open_controls,
)
from .freeze import lock

NAME = "ridge_study"
INDEX = corpus.DOCS / (NAME + ".json")
ROOT = corpus.CACHE / NAME
KEYS = (
    "source_middle_bend",
    "source_middle_speed",
    "middle_bend",
    "middle_speed",
    "middle_balance",
    "middle_bend_air",
    "middle_bend_shared",
    "middle_bend_fraction",
    "middle_speed_air",
    "middle_speed_shared",
    "middle_speed_fraction",
    "low_balance",
    "low_bend_shared",
    "low_speed_shared",
)
MAIN = tuple((a, b, k) for a, b in (("plan", "c0"), ("dry", "plan"), ("w3", "c0")) for k in KEYS)
ALT = tuple(
    (a, b, k)
    for a, b in (
        ("plan", "c0"),
        ("dry", "plan"),
        ("w3", "c0"),
        ("dry", "c0"),
        ("plan", "w3"),
        ("r52", "w3"),
    )
    for k in KEYS
    if (a, b, k) not in MAIN
)


def verify(record=False):
    return lock(
        NAME,
        {"a": level_probe.verify()},
        ("level_audio", "ridges", "ridge_study"),
        extras=(level_probe.INDEX, level_probe.CASES, level_audio.INDEX),
        record=record,
        observed=ROOT.exists(),
    )


def meters(waves, d):
    out = {}
    for other, prefix in ((False, ""), (True, "wide_")):
        x = np.stack([rd.readout(y, d, False, other) for y in waves])
        out.update({prefix + k: v for k, v in {**rd.statistics(x, d), **rd.latent(x, d)}.items()})
    return out


def compare(r, tag):
    if r not in matching.train_rows() + corpus.rows("probe", "welt"):
        raise ValueError("Study only")
    s = r["seed"]
    c = corpus.load(r, True)
    w, b = extended.plan(r)
    _, plan, dry = rd.bases(c, s, w, b)
    probe = r["part"] == "probe"
    v = open_controls.load(r) if probe else extended.labels(r)
    mic = corpus.reference(r)
    d = rd.sites(v)
    target = {}
    for flag, prefix in ((False, ""), (True, "wide_")):
        target.update(
            {prefix + k: u for k, u in rd.statistics(rd.readout(mic, d, True, flag), d).items()}
        )
    scores = {}
    hashes = {}
    sources = dict(
        c0=(prepare(v, s), "base"),
        r52=(prepare(c, s), "base"),
        w3=(body.excitation(body.control(c, "welt"), s, "welt"), "base"),
        plan=(plan, "bands"),
        dry=(dry, "bands"),
    )
    uid = r["uid"]
    if probe:
        known = dict(
            plan=read(corpus.DOCS / "articulation_test.json")["pcm"][uid]["plan"],
            c0=read(corpus.DOCS / "oracle_bands.json")["pcm"][uid]["1111"],
        )
    else:
        known = witness_test.signatures()[uid]
    for key, (src, mode) in sources.items():
        engine = rd.pf.build(src, mode)
        ys = [rd.pf.render(q) for q in rd.replace_air(engine, mode)]
        hashes[key] = [pcm_hash(y) for y in ys]
        if len(set(hashes[key])) != 3 or (key in known and hashes[key][0] != known[key]):
            raise ValueError(("Unexpected PCM", uid, key))
        sites = rd.sites(src.control)
        obs = {**rd.gain(src, sites), **meters(ys, sites)}
        obs.update(count=len(sites.f), pitch=float(np.mean(sites.f)))
        for k, q in target.items():
            obs.update({"mic_" + k: q, "gap_" + k: obs[k] - q, "error_" + k: abs(obs[k] - q)})
        scores[key] = obs
    return dict(
        version=tag,
        part=r["part"],
        sp=r["sp"],
        source=r["source"],
        uid=uid,
        pcm=hashes,
        scores=scores,
    )


def one(job):
    r, tag, report = job
    p = ROOT / (r["uid"] + ".json")
    if not report and not p.exists():
        save(p, compare(r, tag))
    d = read(p)
    if (d["uid"], d["version"], d["source"]) != (r["uid"], tag, r["source"]):
        raise ValueError("Different observations")
    clean()
    return d


def run(tag, workers, report):
    pool = matching.train_rows() + corpus.rows("probe", "welt")
    data = []
    for out in stream(one, [(r, tag, report) for r in pool], workers):
        print(out["uid"], flush=True)
        data.append(out)
    results = {}
    for key, open_ in (("train", False), ("probe", True)):
        group = [r for r in data if (r["part"] == "probe") == open_]
        results[key] = stats.describe(group, MAIN, ALT)
    stats.export(
        NAME, data, dict(version=tag, groups=results, pcm={q["uid"]: q["pcm"] for q in data})
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("record", "verify", "run", "report"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    tag = verify(a.task == "record")
    print(tag, flush=True)
    if a.task in ("run", "report"):
        run(tag, a.workers, a.task == "report")
