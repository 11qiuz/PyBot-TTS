"""Are band energy and periodic correlation interchangeable with extra spectral coefficients?"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from hashlib import sha256
from pathlib import Path
import time
import numpy as np

from .control import clean, load, select, stream
from .corpus import CACHE, DOCS, SPEAKERS, save, read, reference, digest, fingerprint
from .decoding import calibrated_variants, extended_variants
from .moment_fit import DIMS, METHODS, model
from .readout import Examiner
from .lattice import approximate
from .stats import summarize, bootstrap
from .study_lock import lock

ROOT = CACHE / "joint"
FITS = DOCS / "joint-fits.json"
MODULES = (
    "coherence",
    "power_study",
    "power",
    "period_check",
    "octave",
    "resolution",
    "readout",
    "excitation",
    "moments",
    "peak",
    "inverse",
    "expected",
    "encoding",
    "moment_fit",
    "lattice",
    "decoding",
    "moment_study",
)
PRIMARY = (
    ("d40_measured", "d64_inferred", "fine"),
    ("d40_measured", "d64_inferred", "repeat1"),
    ("h40_measured", "h64_inferred", "fine"),
    ("h40_measured", "h64_inferred", "repeat1"),
    ("dynamic", "base", "fine"),
    ("dynamic", "base", "repeat1"),
    ("joint", "power", "repeat3"),
    ("joint", "reverse", "motion"),
)
EXTRA = (
    ("joint", "dynamic"),
    ("period_joint", "joint"),
    ("joint", "diagonal"),
    ("joint", "fixed"),
    ("joint", "reverse"),
    ("joint", "power"),
    ("joint", "repeat"),
    ("joint", "thin20"),
    ("dynamic", "inferred_power"),
    ("dynamic", "analytic"),
    ("dynamic", "offset"),
    ("dynamic", "instant"),
    ("dynamic", "joint"),
    ("joint", "reroll"),
    ("reseed", "seed"),
    ("reroll", "seed"),
    ("reseed", "reroll"),
    ("h40_measured", "h40_inferred"),
    ("h40_measured", "h64_inferred"),
    ("h40_measured", "h40"),
    ("h40_measured", "h64"),
    ("h40_measured", "d40_measured"),
    ("h40_measured", "joint"),
    ("h64", "d64"),
    ("h64_inferred", "d64_inferred"),
    ("h40", "d40"),
    ("d40_measured", "joint"),
    ("d40_measured", "d40"),
    ("d40_measured", "d40_inferred"),
    ("d40_measured", "d64"),
    ("d40_measured", "d64_inferred"),
)
KEYS = ("inside", "bands", "fine", "narrow", "repeat1", "repeat3", "motion", "pitch_far")


def parameters():
    return {
        f"{dim}/{sp}/{m}": sha256(np.ascontiguousarray(model(sp, m, dim)).tobytes()).hexdigest()
        for sp in (*SPEAKERS, "transfer")
        for dim in DIMS
        for m in METHODS[1:]
    }


def version(record=False, pilot=False):
    params = parameters()
    if pilot:
        return digest(
            str(params) + "".join(fingerprint(Path(__file__).with_name(m + ".py")) for m in MODULES)
        )
    started = (ROOT / "reserve").exists()
    if record and not started and not FITS.exists():
        save(FITS, params)
    if read(FITS) != params:
        raise ValueError("Calibration parameters changed")
    return lock("joint", MODULES, extra=(FITS,), record=record, started=started)


def folder(r, tag):
    return ROOT / ("reserve" if r["fold"] == "reserve" else "pilot-" + tag[:12])


def one(job):
    r, tag = job
    path = folder(r, tag) / (r["uid"] + ".json")
    if path.exists():
        rec = read(path)
        if (rec["tag"], rec["source"]) != (tag, r["source"]):
            raise ValueError("Changed reference or decoder")
        return rec
    # C0-only estimates run before opening the extended controls. No target
    # recording is read by any decoder, including the measured variants.
    items = list(calibrated_variants(r)) + list(extended_variants(r))
    if len({k for k, _ in items}) != len(items) or len(items) != 28:
        raise ValueError("Missing or duplicated variant")
    c = load(r)
    restored = approximate(c, 180)
    discrepancy = abs(restored.log_env[c.voiced] - c.log_env[c.voiced])
    dof = np.floor((0.49 * 24000) / c.f0_hz[c.voiced]).astype(int)
    lattice = dict(
        frames=len(dof),
        max_gain_error=float(discrepancy.max()),
        max_knots=int(dof.max()),
        at40=int((dof <= 40).sum()),
        at64=int((dof <= 64).sum()),
        at100=int((dof <= 100).sum()),
    )
    exam = Examiner(c, reference(r))
    scores = {}
    for k, y in items:
        if y.shape != (exam.padded.n_samples,) or not np.isfinite(y).all() or np.max(abs(y)) > 1.0:
            raise ValueError(f"Invalid emission {k}")
        scores[k] = exam.compare(y)
    rec = dict(
        uid=r["uid"], sp=r["sp"], tag=tag, source=r["source"], scores=scores, lattice=lattice
    )
    clean()
    save(path, rec)
    return rec


def summary(rows, a, b, field, primary):
    x = defaultdict(list)
    for r in rows:
        y = r["scores"]
        x[r["sp"]].append(y[a][field] - (y[b][field] if b else 0.0))
    s = summarize(x)
    vals = np.concatenate([x[sp] for sp in SPEAKERS])
    s["negative"] = int(np.sum(vals < 0.0))
    if (a, b, field) in primary:
        tail = 0.025 / len(primary)
        z = bootstrap(tuple(len(x[sp]) for sp in SPEAKERS)) @ vals
        lo, hi = np.quantile(z, [tail, 1.0 - tail])
        s.update(lo=float(lo), hi=float(hi), coverage=1.0 - 2.0 * tail)
    return s


def report(rows, tag, dest):
    arms = list(rows[0]["scores"])
    labels = list(rows[0]["scores"]["base"])
    if any(list(r["scores"]) != arms for r in rows):
        raise ValueError("Inconsistent order")
    values = {a: {k: summary(rows, a, None, k, PRIMARY) for k in labels} for a in arms}
    contrasts = {}
    for a, b in [(a, "base") for a in arms if a != "base"] + list(EXTRA):
        contrasts[f"{a}-{b}"] = {k: summary(rows, a, b, k, PRIMARY) for k in labels}
    data = dict(
        version=tag,
        count=len(rows),
        primary=PRIMARY,
        values=values,
        contrasts=contrasts,
        lattice={r["uid"]: dict(sp=r["sp"], **r["lattice"]) for r in rows},
    )
    save(dest / "joint.json", data)
    with (dest / "joint.csv").open("w", encoding="utf8", newline="") as out:
        w = csv.writer(out)
        w.writerow(["speaker", "uid", "arm", *labels])
        for r in rows:
            for a in arms:
                w.writerow([r["sp"], r["uid"], a, *(r["scores"][a][k] for k in labels)])
    print(*KEYS)
    for a, z in values.items():
        print(a, np.round([z[k]["mean"] for k in KEYS], 4))
    for a, b, k in PRIMARY:
        s = contrasts[f"{a}-{b}"][k]
        print(a, b, k, np.round([s[t] for t in ("mean", "lo", "hi")], 5), s["negative"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("record", "verify", "pilot", "reserve", "report"))
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    tag = version(record=args.task == "record", pilot=args.task == "pilot")
    print(tag, flush=True)
    if args.task not in ("record", "verify"):
        fold = "pilot" if args.task == "pilot" else "reserve"
        jobs = [(r, tag) for r in select([fold])]
        if args.task == "report" and any(
            not (folder(r, tag) / (r["uid"] + ".json")).is_file() for r, _ in jobs
        ):
            raise ValueError("Incomplete")
        before = time.monotonic()
        rows = []
        for item in stream(one, jobs, args.workers):
            rows.append(item)
            if len(rows) % 6 == 0 or len(rows) == 1:
                print(len(rows), round(time.monotonic() - before, 1), flush=True)
        report(rows, tag, DOCS if fold == "reserve" else folder(jobs[0][0], tag))
