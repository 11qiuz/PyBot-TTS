"""B1. Same male speaker, rime, tone and search keys, different source registers."""

from __future__ import annotations
import argparse
from functools import lru_cache
import numpy as np
from ..c0_dynamics.corpus import BANK, read, save
from ..c0_dynamics.control import clean, stream
from ..c0_dynamics.public import pcm_hash, example, FOLDS
from ..cyber_r52.corpus import OUT
from . import corpus, donors, inspection, stats
from .freeze import lock

ROOT = corpus.CACHE / "bridge"
FILES = tuple(OUT / "mf" / (f + "_Calibrated.json") for f in FOLDS)
MAIN = tuple(
    ("low", "mid", k) for k in ("after", "end", "entire", "whole_low", "h1body", "f50", "corr_mid")
)


def verify(record=False):
    return lock(
        "bridge",
        {"index": corpus.verify()},
        ("meter", "source", "inspection", "stats", "donors", "bridge"),
        record=record,
        observed=ROOT.exists(),
        extras=(
            BANK / "male/frames.npy",
            BANK / "male/units.npz",
            BANK / "exp21_bridge.py",
            *FILES,
        ),
    )


@lru_cache(maxsize=1)
def engine():
    from pybot_cyber_larynx.mandarin import MandarinCloner

    model = MandarinCloner()
    voice = model.enroll_dev("welt")
    if voice.route != "deep_male_bridge":
        raise ValueError("Unexpected route")
    proxy = model._engine.sys30.sys21
    original = proxy.bridge
    banks, info = donors.pools(original)
    return model, voice, proxy, original, banks, info


def one(job):
    r, tag = job
    ex = example(r)
    file = ROOT / (ex.uid + ".json")
    if file.exists():
        out = read(file)
        if out["version"] != tag or out["uid"] != ex.uid or out["pcm"] != ex.digest:
            raise ValueError("Stale B1 record")
        return out
    model, voice, proxy, original, banks, info = engine()
    scores = {}
    queries = {}
    for name, table in zip(("low", "mid", "r52"), [*banks, original.rime_pools], strict=True):
        s = donors.Swap(original, table, info["finals"] if name != "r52" else ())
        try:
            proxy.bridge = s
            y = model.speak(
                r["text"], voice=voice, preset="calibrated_speech", seed_idx=ex.seed - 2026
            )
        finally:
            proxy.bridge = original
        if name == "r52" and pcm_hash(y.wav) != ex.digest:
            raise ValueError("Original bridge failed to reproduce frozen R5.2")
        if s.visits == 0 or (name != "r52" and s.changed == 0):
            raise ValueError("Bypassed bridge")
        c = y.ctrl
        m, _ = inspection.inspect(y.wav)
        scores[name] = dict(
            **s.stage, end=donors.marker(c), command_hz=float(np.median(c.f0_hz[c.voiced])), **m
        )
        queries[name] = s.queries.hexdigest()
    if (
        queries["low"] != queries["mid"]
        or scores["low"]["support"] != scores["mid"]["support"]
        or len({v["before"] for v in scores.values()}) != 1
    ):
        raise ValueError("Different candidates, queries or inputs")
    clean()
    rec = dict(
        sp=ex.sp,
        uid=ex.uid,
        part=ex.corpus,
        version=tag,
        pcm=ex.digest,
        queries=queries["low"],
        matches=info,
        scores=scores,
    )
    save(file, rec)
    return rec


def run(tag, workers, report=False):
    rows = [r for src in FILES for r in read(src) if r["sp"] == "welt"]
    if len(rows) != 22 or (
        report and any(not (ROOT / (r["uid"] + ".json")).exists() for r in rows)
    ):
        raise ValueError("Missing DEV22 results")
    data = []
    for r in stream(one, [(r, tag) for r in rows], workers):
        data.append(r)
        print(len(data), r["uid"], flush=True)
    if any(r["matches"] != data[0]["matches"] for r in data):
        raise ValueError("Multiple pools")
    more = [
        (a, b, k)
        for a, b in (("low", "mid"), ("low", "r52"), ("mid", "r52"))
        for k in data[0]["scores"]["low"]
        if (a, b, k) not in MAIN
    ]
    result = stats.describe(data, MAIN, more)
    result.update(
        version=tag,
        matches=data[0]["matches"],
        pcm=len(data),
        queries={r["uid"]: r["queries"] for r in data},
    )
    stats.export("bridge", data, result)
    for _, _, k in MAIN:
        print(k, result["contrasts"]["low-mid"][k]["mean"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("record", "run", "report", "verify"))
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    tag = verify(args.task == "record")
    print(tag, flush=True)
    if args.task in ("run", "report"):
        run(tag, args.workers, args.task == "report")
