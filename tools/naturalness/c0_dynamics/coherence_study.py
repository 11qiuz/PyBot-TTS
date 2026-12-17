"""Independent cycle-coherence probe of C0 and the balanced local timing factorial."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import time

import numpy as np

from .control import HOP, load, pack, select, stream
from .corpus import CACHE, DOCS, save, reference
from .coherence import LABELS, interior, measure
from .features import observation
from .intervention import PAD, apply, pad, plan
from .render import speech
from .stats import summarize
from .study_lock import lock
from .trials import LOOKUP, TRIALS, measurements, paired_values

ROOT = CACHE / "coherence"
ARMS = ("base", "seed", "weak_air", "double_air", "strong_air", "rolled", "steady", "flutter")
FACT = tuple(t.name for t in TRIALS if t.kind == "local" and t.step == 2)
CONDITIONS = ("recording", *ARMS, *FACT)
PAIRS = ("LS", "LF", "LA", "SF", "SA", "FA", "L", "S", "F", "A")


def intervention(c, arm):
    if arm not in ARMS:
        raise ValueError(arm)
    q = c.copy()
    v = c.voiced
    if arm == "weak_air":
        q.bap[v] = 0.004
    elif arm == "double_air":
        q.bap[v] = np.minimum(0.985, 2.0 * q.bap[v])
    elif arm == "strong_air":
        q.bap[v] = 0.93
    elif arm == "rolled":
        q.bap[v] = np.roll(q.bap[v], v.sum() // 2, axis=0)
    elif arm == "steady":
        q.jitter_frac[v] = 0.0
    elif arm == "flutter":
        q.jitter_frac[v] *= 5.0
    return q


def record(r, version):
    plain = load(r)
    c = pad(plain)
    opt = plan(c, "local", 2)
    ok = interior(plain)
    idx = np.flatnonzero(ok & opt.support[PAD:-PAD])[::2]
    if len(idx) < 6:
        raise ValueError(f"Too few probes {r['uid']} {len(idx)}")
    output = {}
    archive = measurements(r)

    def render(arm, ctrl):
        y = speech(ctrl, r["seed"] + (47271 if arm == "seed" else 0))
        if arm in ("base", "seed", *FACT):
            j = LOOKUP[{"base": "c00", "seed": "seed0"}.get(arm, arm)]
            if not np.allclose(archive[j], observation(y, ctrl), rtol=0.0, atol=1.0e-8):
                raise ValueError("Recreated wave differs from factorial observations")
        pitch = ctrl.f0_hz[PAD + idx]
        output[arm] = measure(y, (PAD + idx) * HOP + 60, pitch)

    for arm in ARMS:
        render(arm, intervention(c, arm))
    for arm in FACT:
        render(arm, apply(c, opt, TRIALS[LOOKUP[arm]].signs))
    output["recording"] = measure(reference(r), idx * HOP, plain.f0_hz[idx])
    return np.stack([output[k] for k in CONDITIONS]), idx


def reduce_metrics(values):
    y = values[..., :2]
    ref = y[0]

    def rms(x):
        return np.sqrt(np.mean(x * x, axis=1))

    stats = {}
    for j, mode in enumerate(("guided", "free")):
        z = y[..., j]
        err = z - ref[None, ..., j]
        for h in range(3):
            stats[f"{mode}{h+1}"] = z[..., h].mean(1)
            stats[f"{mode}{h+1}_error"] = rms(err[..., h])
        stats[f"{mode}_fall"] = (z[..., 0] - z[..., 2]).mean(1)
        stats[f"{mode}_sd"] = z[..., 0].std(1)
        stats[f"{mode}_fall_error"] = rms(err[..., 0] - err[..., 2])
    stats["lagdev"] = np.abs(values[..., 0, 2]).mean(1)
    return stats


def one(job):
    r, version = job
    path = ROOT / r["fold"] / (r["uid"] + ".npz")
    if not path.exists():
        values, idx = record(r, version)
        pack(path, version=version, source=r["source"], idx=idx, values=values)
    with np.load(path, allow_pickle=False) as z:
        values = z["values"]
        count = len(z["idx"])
        if (str(z["version"]), str(z["source"])) != (version, r["source"]) or values.shape != (
            len(CONDITIONS),
            count,
            4,
            3,
            3,
        ):
            raise ValueError("Unexpected coherence study record")
    stats = reduce_metrics(values)
    # Use exactly the sign contrasts in the initial study.
    main = np.stack(list(stats.values()), axis=2)
    dummy = np.zeros((len(TRIALS), *main.shape[1:]))
    for k in FACT:
        dummy[LOOKUP[k]] = main[CONDITIONS.index(k)]
    effects = dict(paired_values(dummy, "local", 2))
    if tuple(effects) != PAIRS:
        raise ValueError("Unexpected factorial axes")
    data = {a: main[j] for j, a in enumerate(CONDITIONS) if a not in FACT}
    data.update(effects)
    return r, count, tuple(stats), data


def report(rows, dest, version):
    names = rows[0][2]

    def aggregate(a, i, j, b=None, primary=False):
        groups = defaultdict(list)
        for r, n, axes, y in rows:
            if axes != names or n < 6:
                raise ValueError("Incomplete vector")
            groups[r["sp"]].append(float(y[a][i, j] - (y[b][i, j] if b is not None else 0.0)))
        return summarize(groups, primary=primary)

    with (dest / "coherence.csv").open("w", encoding="utf8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["speaker", "utterance", "centers", "arm", "band", *names])
        for r, n, _, y in rows:
            for a, band in y.items():
                for label, x in zip(LABELS, band, strict=True):
                    w.writerow([r["sp"], r["uid"], n, a, label, *x])
    points = {}
    contrasts = {}
    comparisons = [(a, "recording") for a in ARMS] + [(a, "base") for a in ARMS[1:]]
    for a in rows[0][-1]:
        points[a] = {
            k: {lab: aggregate(a, i, j) for i, lab in enumerate(LABELS)}
            for j, k in enumerate(names)
        }
    for a, b in comparisons:
        contrasts[f"{a}-{b}"] = {
            k: {
                lab: aggregate(
                    a,
                    i,
                    j,
                    b,
                    (a, b, k) == ("base", "recording", "free1") and lab in ("mid", "upper"),
                )
                for i, lab in enumerate(LABELS)
            }
            for j, k in enumerate(names)
        }
    save(
        dest / "coherence.json",
        dict(
            version=version,
            sentences=len(rows),
            centers=sum(item[1] for item in rows),
            values=points,
            contrasts=contrasts,
        ),
    )
    for arm, x in points.items():
        print(
            arm,
            np.round([v["mean"] for v in x["free1"].values()], 4),
            np.round([v["mean"] for v in x["free1_error"].values()], 4),
        )
    for lab in ("mid", "upper"):
        s = contrasts["base-recording"]["free1"][lab]
        print(lab, np.round([s[k] for k in ("mean", "lo", "hi")], 4), s["positive"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("record", "verify", "pilot", "test", "report"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    version = lock(
        "coherence",
        ("coherence", "coherence_study"),
        record=a.task == "record",
        started=(ROOT / "test").exists(),
    )
    print(version, flush=True)
    if a.task in ("pilot", "test", "report"):
        fold = "pilot" if a.task == "pilot" else "test"
        jobs = [(r, version) for r in select([fold])]
        if a.task == "report" and any(
            not (ROOT / fold / (r["uid"] + ".npz")).is_file() for r, _ in jobs
        ):
            raise ValueError("Incomplete")
        t = time.monotonic()
        rows = []
        for x in stream(one, jobs, a.workers):
            rows.append(x)
            if len(rows) % 6 == 0 or len(rows) == 1:
                print(len(rows), round(time.monotonic() - t, 1), flush=True)
        report(rows, DOCS if fold == "test" else ROOT / "pilot", version)
