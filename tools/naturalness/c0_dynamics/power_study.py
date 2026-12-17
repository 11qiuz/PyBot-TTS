"""Does correcting the predicted pitch-dependent level bias recover a measured envelope?"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import time
import numpy as np
from scipy.ndimage import distance_transform_edt as distance

from .control import load, select, stream
from .corpus import CACHE, DOCS, read, reference, save
from .features import bands, observation
from .intervention import PAD, pad
from .power import change, correction, estimate
from .render import speech
from .stats import summarize
from .study_lock import lock

ARMS = ("base", "seed", "comb", "sampled", "smooth", "hp", "nofilter", "full", "opposite", "delay")
PRIMARY = (("full", "base"), ("full", "delay"))
PAIRS = tuple((a, "base") for a in ARMS if a != "base") + tuple(
    ("full", a) for a in ARMS if a not in ("base", "full")
)
ROOT = CACHE / "power"


def measured(c, target, obs):
    """Use fixed masks and remove a single global level per utterance."""
    v = c.voiced[PAD:-PAD]
    active = target[:, -1] > np.percentile(target[:, -1], 90) - 26
    core = active & (distance(v) >= 5)
    edge = active & ((distance(v) + distance(~v)) <= 4)
    if core.sum() < 12 or edge.sum() < 4:
        raise ValueError("Insufficient voiced interior or boundary data")
    e = obs[:, -1] - target[:, -1]
    g = e[active].mean()
    err = obs[:, :-1] - target[:, :-1] - g
    lag = 4
    keep = active[lag:] & active[:-lag]
    motion = (e[lag:] - e[:-lag])[keep]
    return {
        "inside": float(np.std(e[core])),
        "active": float(np.std(e[active])),
        "edge": float(np.sqrt(np.mean((e[edge] - g) ** 2))),
        "delta20": float(np.sqrt(np.mean(motion**2))),
        "bands": float(np.sqrt(np.mean(err[active] ** 2))),
        "shape": float(np.sqrt(np.mean((err[active] - (e[active] - g)[:, None]) ** 2))),
    }


def counterfactual(c, budget, arm):
    if arm in ("base", "seed"):
        return c
    if arm == "opposite":
        amount = correction(budget, sign=1.0)
    elif arm == "delay":
        amount = correction(budget, delay=12)
    else:
        amount = correction(budget, arm)
    return change(c, amount)


def one(args):
    r, version = args
    dest = ROOT / r["fold"] / (r["uid"] + ".json")
    if dest.exists():
        result = read(dest)
        if result["version"] != version or result["source"] != r["source"]:
            raise ValueError("Stale trial")
        return result
    c = pad(load(r))
    budget = estimate(c)
    y = {}
    for arm in ARMS:
        d = counterfactual(c, budget, arm)
        wav = speech(d, r["seed"] + (47271 if arm == "seed" else 0))
        y[arm] = observation(wav, d)
    # The source recording is opened only after all candidates have been rendered.
    target = bands(reference(r), len(c.voiced) - 2 * PAD, 0)
    metrics = {arm: measured(c, target, obs) for arm, obs in y.items()}
    e = y["base"][:, -1] - target[:, -1]
    mask = (distance(c.voiced[PAD:-PAD]) >= 5) & (
        target[:, -1] > np.percentile(target[:, -1], 90) - 26
    )
    correlations = {}
    for k in ("full", "comb", "hp", "sampled", "smooth", "nofilter"):
        predicted = -correction(budget, k)[PAD:-PAD]
        correlations[k] = float(np.corrcoef(predicted[mask], e[mask])[0, 1])
    result = dict(
        uid=r["uid"],
        sp=r["sp"],
        source=r["source"],
        version=version,
        metrics=metrics,
        correlations=correlations,
    )
    save(dest, result)
    return result


def report(data, path, version):
    def aggregate(fn, primary=False):
        d = defaultdict(list)
        for r in data:
            d[r["sp"]].append(fn(r))
        return summarize(d, primary=primary)

    labels = list(data[0]["metrics"]["base"])
    means = {a: {k: aggregate(lambda r: r["metrics"][a][k])["mean"] for k in labels} for a in ARMS}
    contrasts = {
        f"{a}-{b}": {
            k: aggregate(
                lambda r: r["metrics"][a][k] - r["metrics"][b][k],
                (a, b) in PRIMARY and k == "inside",
            )
            for k in labels
        }
        for a, b in PAIRS
    }
    corr = {k: aggregate(lambda r: r["correlations"][k]) for k in data[0]["correlations"]}
    save(
        path / "power.json",
        dict(version=version, count=len(data), arms=means, contrasts=contrasts, correlations=corr),
    )
    with (path / "power.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["sp", "uid", "arm", *labels, "predicted_error_r"])
        for r in data:
            for a in ARMS:
                writer.writerow(
                    [
                        r["sp"],
                        r["uid"],
                        a,
                        *[r["metrics"][a][k] for k in labels],
                        r["correlations"].get(a, ""),
                    ]
                )
    print(labels)
    for a, m in means.items():
        print(a, np.round(list(m.values()), 4))
    for k in ("full-base", "full-delay", "full-smooth"):
        v = contrasts[k]["inside"]
        print(
            k,
            np.round([v["mean"], v["lo"], v["hi"]], 5),
            np.round(list(v["by_speaker"].values()), 4),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("record", "verify", "pilot", "test", "report"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    version = lock(
        "power",
        ("power", "power_study"),
        record=a.task == "record",
        started=(ROOT / "test").exists(),
    )
    print(version, flush=True)
    if a.task not in ("record", "verify"):
        fold = "pilot" if a.task == "pilot" else "test"
        jobs = [(r, version) for r in select([fold])]
        if a.task == "report" and any(
            not (ROOT / fold / (r["uid"] + ".json")).exists() for r, _ in jobs
        ):
            raise ValueError("Missing trials")
        rows = []
        start = time.monotonic()
        for x in stream(one, jobs, a.workers):
            rows.append(x)
            if len(rows) % 6 == 0:
                print(len(rows), round(time.monotonic() - start, 1), flush=True)
        report(rows, DOCS if fold == "test" else ROOT / "pilot", version)
