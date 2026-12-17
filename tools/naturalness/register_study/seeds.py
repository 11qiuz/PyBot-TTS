"""Factorial isolation of three procedural randomness sources on the S1 controls."""

from __future__ import annotations
import argparse
import csv
from itertools import product, permutations
import numpy as np
from ..c0_dynamics import paired
from ..c0_dynamics.control import load, clean
from ..c0_dynamics.gating import Synth
from ..c0_dynamics.corpus import read, save
from ..c0_prediction.support import design
from ..c0_solver import corpus as s1, solver
from .corpus import DOCS, CACHE
from . import source
from .freeze import lock

ROOT = CACHE / "seeds"
DELTA = 676651
ARMS = tuple("".join(bits) for bits in product("01", repeat=3))
MAIN = tuple(
    (a, b, k)
    for a, b in (
        ("100", "000"),
        ("010", "000"),
        ("001", "000"),
        ("010", "100"),
        ("111", "010"),
        ("111", "100"),
    )
    for k in ("q_raw", "loss")
)
EXTRA = (("110", "010"), ("110", "100"), ("111", "110"), ("111", "000"))


def verify(record=False):
    return lock(
        "seeds",
        {"s1": s1.verify()},
        ("seeds", "source"),
        record=record,
        observed=ROOT.exists(),
        extras=(s1.DOCS / "positive.csv",),
    )


def effects(scores):
    keys = list(scores["000"])
    x = {a: np.array([scores[a][k] for k in keys]) for a in ARMS}
    pieces = np.zeros((3, len(keys)))
    for order in permutations(range(3)):
        before = "000"
        for i in order:
            after = before[:i] + "1" + before[i + 1 :]
            pieces[i] += (x[after] - x[before]) / 6.0
            before = after
    if np.max(abs(pieces.sum(0) - (x["111"] - x["000"]))) > 1e-11:
        raise ValueError("Attributions failed to add up")
    interaction = x["110"] + x["000"] - x["100"] - x["010"]
    return {
        name: dict(zip(keys, row.tolist(), strict=True))
        for name, row in zip(
            ("clock", "air", "room", "clock_air", "zero"),
            (*pieces, interaction, np.zeros_like(interaction)),
            strict=True,
        )
    }


def one(job):
    r, tag = job
    dest = ROOT / (r["uid"] + ".json")
    if dest.exists():
        rec = read(dest)
        if (rec["version"], rec["uid"], rec["source"]) != (tag, r["uid"], r["source"]):
            raise ValueError("Stale seed trial")
        return rec
    c = load(r)
    _, pi, _ = design(c)
    pair = source.pair(c, r["seed"], DELTA)
    q = [Synth(c, a.seed) for a in pair]
    x = solver.planted(len(pi), r["seed"])
    wave = solver.raw(q[0], x)
    goal = q[0].core.analysis.encode(wave)
    m = q[0].meter.encode(wave)
    scores = {}
    for arm in ARMS:
        h, n, t = map(int, arm)
        engine = source.mixed(q[h], c, pair[h], pair[n].seed, pair[t].seed)
        z, steps = solver.invert(engine, goal, m, pi, "free")
        _, d = solver.diagnostics(engine, goal, m, z[solver.LONG], pi)
        d["steps"] = steps
        scores[arm] = d
    clean()
    out = dict(
        sp=r["sp"],
        uid=r["uid"],
        source=r["source"],
        version=tag,
        sites=int(q[0].core.analysis.voiced.sum()),
        corpus=r["fold"],
        scores=scores,
    )
    save(dest, out)
    return out


def report(records, tag):
    ref = {(r["sp"], r["uid"]): r["scores"] for r in records}
    if len(ref) != 72:
        raise ValueError("Need all S1 cases")
    matched = 0
    with (s1.DOCS / "positive.csv").open(encoding="utf8", newline="") as f:
        for r in csv.DictReader(f):
            arm = {"same_free66": "000", "other_free66": "111"}.get(r["arm"])
            if arm:
                for k, v in ref[r["speaker"], r["uid"]][arm].items():
                    if abs(float(r[k]) - v) > 1.0e-9:
                        raise ValueError("S1 baseline changed " + k)
                matched += 1
    if matched != 144:
        raise ValueError("Missing overlap")
    pairs = tuple(dict.fromkeys([(x, y) for x, y, _ in MAIN] + list(EXTRA)))
    terms = [dict(r, scores=effects(r["scores"])) for r in records]
    for name, data, comb, primary in [
        ("seeds", records, pairs, tuple(("train", *x) for x in MAIN)),
        ("seed_credit", terms, [(k, "zero") for k in ("clock", "air", "room", "clock_air")], ()),
    ]:
        z = paired.describe(data, comb, primary=primary)
        z.update(version=tag, primary=primary, matched=matched)
        paired.export(name, data, z, DOCS)
        for k, m in z["scores"].items():
            print(k, m["q_raw"]["mean"], m["loss"]["mean"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("record", "run", "verify", "report"))
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    tag = verify(args.task == "record")
    print(tag, flush=True)
    if args.task in ("run", "report"):
        items = s1.rows()
        if args.task == "report" and any(not (ROOT / (r["uid"] + ".json")).exists() for r in items):
            raise ValueError("No completed trials")
        report(paired.collect([(r, tag) for r in items], args.workers, one), tag)
