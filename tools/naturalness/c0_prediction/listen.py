"""Matched-level C0 and text demonstrations, fixed before seeing any text scores."""

from __future__ import annotations
import argparse
from ..c0_dynamics.control import clean, load, select, stream
from ..c0_dynamics.corpus import read, save
from ..c0_dynamics.listen import publish, PILOT, TEXT, GAP
from ..c0_dynamics.public import examples, load_public, pcm_hash
from ..c0_dynamics.pulse_listen import LINES
from ..c0_dynamics.pulse_study import CONFIG
from . import labels, transfer
from .corpus import DEST
from .synth import Renderer

PICKS = ("base", "local", "anchor", "joint")
C0_NAMES = ("01-Voice", "02-Counting")
ORDER = ("原合成", "只预测高频调制", "再预测分带功率", "再预测两周期关系")


def one(job):
    sample, check = job
    if sample in PILOT:
        j = PILOT.index(sample)
        r = next(r for r in select(["pilot"]) if r["uid"] == sample)
        c = load(r)
        engine = Renderer(c, r["seed"], r["sp"])
        waves = [engine.render(k).signal for k in PICKS]
        t, m = labels.fetch(r)
        waves.append(engine.q.solve(t, m, CONFIG)[0])
        info = dict(uid=sample, sp=r["sp"], text=LINES[j], kind="C0", check=check)
        ab = publish(DEST, C0_NAMES[j], [*ORDER, "37 项同次实测"], waves, **info)
        seq = publish(
            DEST,
            ("03-Clock", "04-Clock")[j],
            ["反序", "段均值", "逐点预测"],
            [engine.render(k).signal for k in ("reverse", "flat")] + [waves[1]],
            **info,
        )
        clean()
        return [ab, seq]
    name, sp, uid, text = sample
    w = next(w for w in examples() if w.sp == sp and w.uid == uid)
    engine = Renderer(load_public(w), w.seed, "BZ" if sp == "studio" else "transfer", text=True)
    waves = [engine.render(k).signal for k in PICKS]
    if pcm_hash(waves[0]) != w.digest:
        raise ValueError("Frozen text baseline mismatch")
    result = publish(DEST, name, ORDER, waves, uid=uid, sp=sp, text=text, kind="R52", check=check)
    clean()
    return [result]


def main(check, workers):
    tag = transfer.verify()
    jobs = [(s, check) for s in (*PILOT, *TEXT)]
    if not check:
        DEST.mkdir(exist_ok=True, parents=True)
    items = []
    for batch in stream(one, jobs, workers):
        items.extend(batch)
        print([r["file"] for r in batch], flush=True)
    obj = dict(version=tag, gap=GAP, items=sorted(items, key=lambda x: x["file"]))
    path = DEST / "manifest.json"
    if not path.exists() and not check:
        save(path, obj)
    if read(path) != obj:
        raise ValueError("Unexpected demo metadata")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    main(a.check, a.workers)
