"""Factorial timing-versus-distribution interventions in C0 and the fixed text controls."""

from __future__ import annotations
import argparse
import csv
import numpy as np

from ..c0_dynamics import domain, domain_study, paired, public
from ..c0_dynamics.coherence import interior
from ..c0_dynamics.control import clean, load, select
from ..c0_dynamics.corpus import read, save, reference
from ..c0_dynamics.pulse_study import CONFIG
from ..c0_dynamics.readout import rms
from . import depth, extension, labels, moments, ordering, pitch_readout, support
from .corpus import CACHE, DOCS
from .evaluation import compare, measure
from .registry import lock
from .synth import Renderer

ROOT = CACHE / "ordering"
C0 = (
    ("pa", "aa", "cm_mismatch"),
    ("ap", "aa", "cm_mismatch"),
    ("pa", "pp", "cm_mismatch"),
    ("pa", "aa", "ac_mismatch"),
    ("pa", "aa", "cm_lost"),
    ("pa", "aa", "repeat1"),
    ("pa", "run_pa", "cm_mismatch"),
    ("op", "pp", "cm_mismatch"),
    ("po", "pp", "cm_mismatch"),
    ("op", "po", "cm_mismatch"),
    ("op", "po", "repeat1"),
    ("op", "po", "ac_mismatch"),
    ("op", "po", "goal"),
    ("op", "po", "achieved"),
)
TEXT = (
    ("pa", "aa", "minimum_missing"),
    ("ap", "aa", "minimum_missing"),
    ("pa", "pp", "minimum_missing"),
    ("ap", "pp", "minimum_missing"),
    ("pa", "ap", "minimum_missing"),
    ("pa", "ap", "minimum_octave"),
    ("pa", "ap", "ac_missing"),
    ("pa", "ap", "neighbors"),
    ("pa", "run_pa", "minimum_missing"),
    ("ap", "run_ap", "minimum_missing"),
)
EXTRA = (
    ("pp", "aa"),
    ("pa", "ap"),
    ("run_pa", "aa"),
    ("run_ap", "pp"),
    ("aa", "anchor"),
    ("pa", "anchor"),
    ("pp", "anchor"),
    ("joint", "anchor"),
)
C_EXTRA = (("oo", "pp"), ("op", "oo"), ("po", "oo"), ("oo", "aa"), ("oa", "aa"), ("ao", "aa"))


def verify(record=False):
    domain_study.verify()
    if record:
        extension.verify()
    return lock(
        "order",
        (
            "labels",
            "features",
            "depth",
            "moments",
            "synth",
            "evaluation",
            "support",
            "pitch_readout",
            "extension",
            "ordering",
            "order_study",
        ),
        record=record,
        observed=ROOT.exists() or any(labels.path(r).exists() for r in extension.rows("follow")),
        extra=(
            extension.PATH,
            DOCS / "bridge-lock.json",
            DOCS / "support_text-lock.json",
            DOCS / "support_text.csv",
        ),
        models=depth.files() + moments.files() + support.files(),
    )


def info(r):
    if isinstance(r, public.Example):
        return r.sp, r.uid, r.corpus, r.digest
    if r["fold"] not in ("pilot", "follow"):
        raise ValueError("Unexpected ordering block")
    return r["sp"], r["uid"], r["fold"], r["source"]


def path(r):
    sp, uid, fold, _ = info(r)
    return ROOT / fold / (sp + "_" + uid + ".json")


def one(job):
    r, tag, dtag = job
    sp, uid, group, source = info(r)
    text = isinstance(r, public.Example)
    pilot = group == "pilot"
    dest = path(r)
    if not pilot and dest.exists():
        row = read(dest)
        if (row["version"], row["source"], row["sp"], row["uid"]) != (tag, source, sp, uid):
            raise ValueError("Obsolete order trial")
        return row
    if text:
        c = public.load_public(r)
        engine = Renderer(c, r.seed, "BZ" if sp == "studio" else "transfer", text=True)
    else:
        c = load(r)
        engine = Renderer(c, r["seed"], sp)
    tracks, w, v = ordering.make(engine)
    q = engine.q
    waves = {k: engine.render(k).signal for k in ("base", "anchor", "joint")}
    if text and public.pcm_hash(waves["base"]) != source:
        raise ValueError("Invalid R5.2 seed")
    goals = {"base": engine.own, "anchor": engine.own, "joint": engine.estimate}

    def emit(items):
        for label, target in items:
            goals[label] = target
            waves[label] = q.solve(target, engine.m, CONFIG)[0]

    emit(ordering.public(engine, w, v, tracks))
    if not text:
        if not pilot:
            labels.analyze(r)
        t, m = labels.fetch(r)
        emit(ordering.measured(engine, w, v, tracks, t))
        row = measure(r, c, q, waves, t, m)
        scores = row["scores"]
        ix = np.flatnonzero(interior(c))
        actual = pitch_readout.read(reference(r), ix, 0)
        true_q = support.aggregate(t.first, w)
    else:
        ix, _, neighbors = domain.neighborhood(c, dtag)
        _, _, other = domain.neighborhood(engine.command, dtag)
        scores = {}
        row = dict(sp=sp, uid=uid, corpus=group, source=source, sites=len(ix), scores=scores)
    if len(waves) != (9 if text else 14):
        raise ValueError("Missing ordering interventions")
    for name, y in waves.items():
        probe = pitch_readout.read(y, ix, engine.origin)
        goal = support.aggregate(goals[name].first, w)
        realized = support.aggregate(q.core.analysis.encode(y).first, w)
        if text:
            out, signal, _ = domain.observe(c, y, engine.origin, dtag, ix, neighbors)
            out["neighbors_root"] = rms(signal - other)
            out["ac_missing"] = float((probe["ac"].pitch == 0.0).mean())
            scores[name] = out
        else:
            out = scores[name]
            out.update(pitch_readout.compare(actual, probe))
            out["goal"] = rms((goal - true_q)[v])
            out["achieved"] = rms((realized - true_q)[v])
        out["q_target"] = float(goal[v].mean())
        out["q_std"] = float(goal[v].std())
        out["q_measured"] = float(realized[v].mean())
        out["q_realization"] = rms((realized - goal)[v])
        valid = v[:-1] & v[1:]
        out["q_step"] = rms(np.diff(goal)[valid])
    for i in ("a", "p") if text else ordering.CODES:
        for k in ("q_target", "q_std"):
            if (
                np.ptp([scores[j + i][k] for j in (("a", "p") if text else ordering.CODES)])
                > 1.0e-9
            ):
                raise ValueError("Changed Q distribution")
    row["version"] = tag
    clean()
    if not pilot:
        save(dest, row)
    return row


def effects(scores, text):
    metrics = list(scores["aa"])
    x = {k: np.array([v[name] for name in metrics]) for k, v in scores.items()}
    out = {"zero": np.zeros(len(metrics))}
    for a, b in (("ap",) if text else ("ap", "po", "ao")):
        start = x[a + a]
        end = x[b + b]
        time = 0.5 * (x[b + a] - start + end - x[a + b])
        level = 0.5 * (x[a + b] - start + end - x[b + a])
        if not np.allclose(time + level, end - start, atol=1.0e-10):
            raise ValueError("Unbalanced decomposition")
        out[a + b + "_time"] = time
        out[a + b + "_values"] = level
        out[a + b + "_interaction"] = end - x[a + b] - x[b + a] + start
    return {k: dict(zip(metrics, v.tolist(), strict=True)) for k, v in out.items()}


def report(records, tag, text):
    meta = {}
    if text:
        index = {(r["sp"], r["uid"]): r["scores"] for r in records}
        lookup = {
            "preserve": "aa",
            "direct": "pp",
            "base": "base",
            "anchor": "anchor",
            "joint": "joint",
        }
        count = 0
        with (DOCS / "support_text.csv").open(encoding="utf8", newline="") as f:
            for r in csv.DictReader(f):
                if r["arm"] in lookup:
                    u = index[r["speaker"], r["uid"]][lookup[r["arm"]]]
                    for k in (
                        "minimum_missing",
                        "minimum_octave",
                        "neighbors",
                        "command",
                        "neighbors_root",
                    ):
                        if abs(float(r[k]) - u[k]) > 1.0e-10:
                            raise ValueError("P4T reference trial mismatch")
                    count += 1
        if count != 550:
            raise ValueError("Missing P4T results")
        meta["matched"] = count
    terms = [dict(r, scores=effects(r["scores"], text)) for r in records]
    cols = [(k, "zero") for k in terms[0]["scores"] if k != "zero"]
    name = "order_text" if text else "order"
    compare(
        name,
        records,
        tag,
        TEXT if text else C0,
        EXTRA if text else EXTRA + C_EXTRA,
        text=text,
        metadata=meta,
    )
    compare(name + "_effects", terms, tag, (), cols, text=text)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("record", "verify", "run", "text", "report", "pilot"))
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    if args.task == "pilot":
        sample = one((select(["pilot"])[0], "pilot", "pilot"))
        print(effects(sample["scores"], False)["ap_time"]["cm_lost"])
    else:
        tag = verify(args.task == "record")
        print(tag, flush=True)
        if args.task in ("run", "text", "report"):
            for is_text in ((False, True) if args.task == "report" else (args.task == "text",)):
                items = public.examples() if is_text else extension.rows("follow")
                if args.task == "report" and any(not path(r).exists() for r in items):
                    raise ValueError("Missing observations")
                dtag = domain_study.verify()
                report(
                    paired.collect([(r, tag, dtag) for r in items], args.workers, one), tag, is_text
                )
