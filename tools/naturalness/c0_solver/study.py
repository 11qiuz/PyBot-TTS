"""Planted solutions, perfect observations and off-diagonal first-moment weights."""

from __future__ import annotations
import argparse
import csv
import numpy as np

from ..c0_dynamics import paired
from ..c0_dynamics.control import clean, load, select
from ..c0_dynamics.corpus import reference, read, save
from ..c0_dynamics.feedback import normalize
from ..c0_dynamics.gating import Synth
from ..c0_dynamics.readout import Examiner, rms
from ..c0_prediction import labels, ordering, pitch_readout, support
from ..c0_prediction.corpus import DOCS as HISTORY
from ..c0_prediction.synth import Renderer
from . import solver
from .corpus import DOCS, path, rows, verify

PLANTED = (
    ("same_plain22", "same_dry", "q_raw"),
    ("same_plain66", "same_plain22", "q_raw"),
    ("same_free66", "same_plain66", "q_raw"),
    ("same_free66", "same_plain66", "loss"),
    ("other_free66", "same_free66", "q_raw"),
    ("other_free66", "same_free66", "loss"),
    ("other_plain22", "same_plain22", "q_raw"),
    ("other_dry", "same_dry", "q_raw"),
)
REAL = (
    ("mix_plain66", "mix_plain22", "q_raw"),
    ("mix_free66", "mix_plain66", "q_raw"),
    ("full_plain66", "full_plain22", "q_raw"),
    ("full_free66", "full_plain66", "q_raw"),
    ("full_plain66", "mix_plain66", "q_raw"),
    ("full_plain66", "mix_plain66", "repeat1"),
    ("mix_rank66", "mix_diag66", "q_raw"),
    ("mix_rank66", "mix_diag66", "repeat1"),
    ("mix_rank66", "mix_diag66", "cm_mismatch"),
    ("mix_rank66", "mix_diag66", "ac_mismatch"),
    ("full_rank66", "full_diag66", "q_raw"),
    ("full_rank66", "full_diag66", "repeat1"),
    ("full_rank66", "full_diag66", "cm_mismatch"),
    ("full_rank66", "full_diag66", "ac_mismatch"),
    ("pred_rank66", "pred_diag66", "q_raw"),
    ("pred_rank66", "pred_diag66", "q_reference"),
    ("pred_rank66", "pred_diag66", "repeat1"),
    ("pred_rank66", "pred_diag66", "cm_mismatch"),
    ("pred_rank66", "pred_diag66", "ac_mismatch"),
    ("pred_rank66", "pred_diag66", "fine"),
)


def probes(q, t, m, pi, modes):
    for mode in modes:
        checkpoints, count = solver.invert(q, t, m, pi, mode)
        for i, x in checkpoints.items():
            yield mode + str(i), x, min(i, count)


def positive(c, q, seed, pi):
    n = len(pi)
    known = solver.planted(n, seed)
    raw = solver.raw(q, known)
    goal = q.core.analysis.encode(raw)
    m = q.meter.encode(raw)
    _, witness = solver.diagnostics(q, goal, m, known, pi)
    if any(witness[k] != 0.0 for k in ("q_raw", "r", "s", "m", "power")):
        raise ValueError("Missing constructive witness")
    scores = {"witness": dict(**witness, steps=0)}
    for prefix, engine in (("same", q), ("other", Synth(c, seed + 676651))):

        def measure(key, x, steps):
            _, out = solver.diagnostics(engine, goal, m, x, pi)
            scores[prefix + "_" + key] = dict(**out, steps=steps)

        measure("dry", np.zeros_like(known), 0)
        for key, x, steps in probes(engine, goal, m, pi, ("plain", "free")):
            measure(key, x, steps)
    return scores


def natural(c, engine, t, m, pi, tracks, v, r):
    q = engine.q
    true_q = support.aggregate(t.first, pi)
    target = ordering.constrain(engine, pi, true_q)
    pred = ordering.constrain(engine, pi, tracks["p"])
    # No measured waveforms, phases or residuals in any call to the optimizer.
    waves = {}
    scores = {}
    for prefix, a, b in [("mix", target, engine.m), ("full", t, m), ("pred", pred, engine.m)]:
        modes = ("plain", "free", "diag", "rank") if prefix != "pred" else ("plain", "diag", "rank")
        for key, x, steps in probes(q, a, b, pi, modes):
            name = prefix + "_" + key
            raw, z = solver.diagnostics(q, a, b, x, pi)
            y = normalize(raw)
            w = support.aggregate(q.core.analysis.encode(y).first, pi)
            z["q_reference"] = rms((w - true_q)[v])
            z["steps"] = steps
            scores[name] = z
            waves[name] = y
    ref = reference(r)
    examiner = Examiner(c, ref)
    actual = pitch_readout.read(ref, examiner.index, 0)
    for name, y in waves.items():
        u = examiner.compare(y, engine.origin)
        probe = pitch_readout.read(y, examiner.index, engine.origin)
        scores[name].update({k: u[k] for k in ("repeat1", "repeat3", "fine", "motion", "narrow")})
        scores[name].update(pitch_readout.compare(actual, probe))
    return scores, len(examiner.index)


def one(job):
    r, tag = job
    if r["fold"] not in ("pilot", "follow"):
        raise ValueError("Only the declared controls can enter")
    pilot = r["fold"] == "pilot"
    dest = path(r)
    if not pilot and dest.exists():
        out = read(dest)
        if (out["version"], out["source"], out["uid"], out["sp"]) != (
            tag,
            r["source"],
            r["uid"],
            r["sp"],
        ):
            raise ValueError("Changed solver record")
        return out
    c = load(r)
    engine = Renderer(c, r["seed"], r["sp"])
    tracks, pi, v = ordering.make(engine)
    check = positive(c, engine.q, r["seed"], pi)
    t, m = labels.fetch(r)
    real, n = natural(c, engine, t, m, pi, tracks, v, r)
    clean()
    out = dict(
        sp=r["sp"],
        uid=r["uid"],
        corpus=r["fold"],
        version=tag,
        source=r["source"],
        sites=n,
        voiced=int(v.sum()),
        positive=check,
        real=real,
    )
    if not pilot:
        save(dest, out)
    return out


def matched(records):
    matrix = {(r["sp"], r["uid"]): r for r in records}
    count = 0
    with (HISTORY / "order.csv").open(encoding="utf8", newline="") as f:
        for old in csv.DictReader(f):
            key = {"oo": "mix_plain22", "pp": "pred_plain22"}.get(old["arm"])
            if key is None:
                continue
            trial = matrix[old["speaker"], old["uid"]]
            new = trial["real"][key]
            for k in (
                "achieved",
                "repeat1",
                "repeat3",
                "fine",
                "motion",
                "cm_mismatch",
                "ac_mismatch",
            ):
                if abs(float(old[k]) - new["q_reference" if k == "achieved" else k]) > 1e-9:
                    raise ValueError(f"Prior measurement changed {old['uid']} {key} {k}")
            count += 1
    if count != 144:
        raise ValueError("Missing previous arms")
    return count


def report(records, tag):
    count = matched(records)
    for name, main in (("positive", PLANTED), ("real", REAL)):
        if name == "positive":
            extra = [(k, "witness") for k in records[0][name] if k != "witness"]
        else:
            extra = [
                (a + b, a + "plain22")
                for a in ("mix_", "full_", "pred_")
                for b in ("rank22", "rank66", "diag66", "plain66")
            ]
            extra.extend((a + "rank22", a + "diag22") for a in ("mix_", "full_", "pred_"))
        pairs = tuple(dict.fromkeys([(a, b) for a, b, _ in main] + extra))
        data = [
            dict(
                sp=r["sp"],
                uid=r["uid"],
                corpus=r["corpus"],
                sites=r["voiced" if name == "positive" else "sites"],
                scores=r[name],
            )
            for r in records
        ]
        primary = tuple(("train", *x) for x in main)
        summary = paired.describe(data, pairs, primary=primary)
        summary.update(primary=primary, version=tag, matched=count)
        paired.export(name, data, summary, DOCS)
        for a, b, k in main:
            v = summary["contrasts"][a + "-" + b][k]
            print(a, b, k, np.round([v[m] for m in ("mean", "lo", "hi")], 6), v["negative"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("pilot", "record", "verify", "run", "report"))
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    if args.task == "pilot":
        sample = one((select(["pilot"])[0], "pilot"))
        print(len(sample["positive"]), len(sample["real"]))
    else:
        tag = verify(args.task == "record")
        print(tag, flush=True)
        if args.task in ("run", "report"):
            items = rows()
            if args.task == "report" and any(not path(r).exists() for r in items):
                raise ValueError("Missing results")
            report(paired.collect([(r, tag) for r in items], args.workers, one), tag)
