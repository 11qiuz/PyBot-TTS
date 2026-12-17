"""Independent checks of the double-period mechanism and the cost of partial reanalysis."""

from __future__ import annotations
import argparse
from collections import defaultdict
import csv
import itertools

import numpy as np

from .control import HOP, load, select, stream, clean
from .corpus import CACHE, DOCS, read, save, reference
from .render import speech
from .intervention import pad, PAD, runs
from .coherence import measure, interior
from .features import observation, bands
from .period_check import estimate, distance, probe
from .octave import ridges, choose, adjust, recalc
from .resolution import detail, specdist
from .power_study import measured
from .stats import summarize
from .study_lock import lock

ROOT = CACHE / "period"
FOCUS = "SSB0394"
NAMES = ("F", "E", "A")
ARMS = tuple("".join(q) or "base" for j in range(4) for q in itertools.combinations(NAMES, j))
CRITERIA = (("first", 0.16, 0.0), ("minimum", 0.0, 0.005))
METRICS = ("narrow", "rho1", "rho2", "bands", "level", "jumps", "first", "minimum")


def verify(record=False):
    return lock(
        "period",
        (
            "resolution",
            "period_check",
            "octave",
            "octave_study",
            "coherence",
            "power_study",
            "power",
        ),
        extra=(DOCS / "coherence-lock.json", DOCS / "power-lock.json"),
        record=record,
        started=(ROOT / "restore").exists(),
    )


def probe_suite():
    from types import SimpleNamespace

    d = {}
    for case in ("low", "soft", "one", "high"):
        rows = []
        for j in range(1000, 1036):
            y, f = probe(j, case)
            ix = np.arange(0, len(f), HOP)
            c = SimpleNamespace(f0_hz=2 * f[ix], voiced=np.ones(len(ix), bool))
            cut = slice(10, -10)
            sel = choose(c, ridges(y, c))
            row = [float(sel[cut].mean())]
            for _, first, tol in CRITERIA:
                found, _ = estimate(y, ix, first_below=first, tolerance=tol)
                row.extend(
                    [
                        float((distance(found, c.f0_hz * ratio)[cut] < 1.5).mean())
                        for ratio in (1.0, 0.5)
                    ]
                )
            rows.append(row)
        d[case] = dict(means=np.mean(rows, axis=0).tolist(), values=rows)
    return dict(
        keys=["selected", "first_high", "first_low", "minimum_high", "minimum_low"], stats=d
    )


def replace_part(c, e, arm):
    if arm not in ARMS:
        raise ValueError(arm)
    q = c.copy()
    for key, field in zip(NAMES, ("f0_hz", "log_env", "bap"), strict=True):
        if key in arm:
            setattr(q, field, getattr(e, field).copy())
    return q


def cycles(c):
    return int(sum(np.sum(abs(np.diff(np.log2(c.f0_hz[a:b]))) > 0.65) for a, b in runs(c.voiced)))


def track(y, centers):
    return {
        name: estimate(y, centers, first_below=first, tolerance=tol)[0]
        for name, first, tol in CRITERIA
    }


def one(job):
    r, version = job
    out = ROOT / r["fold"] / (r["uid"] + ".json")
    if out.exists():
        record = read(out)
        if record["version"] != version or record["source"] != r["source"]:
            raise ValueError("Stale trial")
        return record
    c = load(r)
    x = reference(r)
    sel = choose(c, ridges(x, c))
    old = recalc(x, c, c.voiced)
    for key in ("log_env", "bap"):
        if not np.allclose(getattr(c, key), getattr(old, key), atol=1.0e-8, rtol=0.0):
            raise ValueError(f"Analysis not reproducible {key}")
    e = recalc(x, adjust(c, sel), sel)
    # Synthesizer sees only acoustic controls. Reuse the baseline only for exact no-ops.
    waves = {}
    for name in ARMS:
        waves[name] = (
            waves["base"]
            if name != "base" and not sel.any()
            else speech(pad(replace_part(c, e, name)), r["seed"])
        )
    frames = np.flatnonzero(interior(c))
    if len(frames) < 4:
        raise ValueError("Insufficient voiced interior")
    active = sel[frames]
    t = HOP * frames
    origin = PAD * HOP + 60
    f = c.f0_hz[frames]
    original = detail(x, t)
    rho = measure(x, t, f)[:, 1, :, 1]
    pitch = track(x, t)
    compare = {}
    for key, q in pitch.items():
        compare[key] = {
            "same": int(((distance(q, f) < 1.5) & active).sum()),
            "twice": int(((distance(q, 0.5 * f) < 1.5) & active).sum()),
            "silent": int(((q == 0) & active).sum()),
        }
    target = bands(x, len(c.voiced), 0)
    z = {}
    for name, wav in waves.items():
        if name != "base" and not sel.any():
            z[name] = z["base"]
            continue
        q = replace_part(c, e, name)
        unpadded = pad(q)
        b = measured(unpadded, target, observation(wav, unpadded))
        y = detail(wav, t + origin)
        error = specdist(original, y)
        periods = measure(wav, t + origin, f)[:, 1, :, 1]
        absdiff = np.sqrt(np.mean((rho - periods) ** 2, axis=0))
        pred = track(wav, t + origin)
        measures = dict(
            narrow=float(error.mean()),
            rho1=float(absdiff[0]),
            rho2=float(absdiff[1]),
            bands=b["bands"],
            level=b["inside"],
            jumps=cycles(q),
        )
        for key, raw in pitch.items():
            ok = raw > 0
            if not ok.any():
                raise ValueError("No independent pitch estimates")
            measures[key] = float((distance(raw, pred[key])[ok] > 7.0).mean())
        measures["local"] = float(error[active].sum())
        measures["gap"] = float((periods - rho)[:, 0].mean())
        stable = (
            (distance(pitch["minimum"], f) < 1.5) & (distance(pitch["first"], f) < 1.5) & ~active
        )
        measures["stable"] = float((periods - rho)[stable, 0].mean()) if stable.any() else None
        z[name] = measures
    record = dict(
        uid=r["uid"],
        sp=r["sp"],
        source=r["source"],
        version=version,
        counts=dict(
            total=len(frames),
            selected=int(active.sum()),
            marked=int(sel.sum()),
            voice=int(c.voiced.sum()),
        ),
        pitch=compare,
        data=z,
    )
    clean()
    save(out, record)
    return record


def report(rows, version, dest):
    def collect(part):
        def agg(fn, primary=False):
            groups = defaultdict(list)
            for r in part:
                v = fn(r)
                if v is not None:
                    groups[r["sp"]].append(v)
            return summarize(groups, primary=primary)

        stats = (*METRICS, "gap", "stable")
        means = {
            name: {field: agg(lambda r: r["data"][name][field])["mean"] for field in stats}
            for name in ARMS
        }
        counts = {k: sum(r["counts"][k] for r in part) for k in part[0]["counts"]}
        pitches = {
            name: {k: sum(r["pitch"][name][k] for r in part) for k in part[0]["pitch"][name]}
            for name, _, _ in CRITERIA
        }
        pairs = {}
        for a, b in [("FEA", "base"), ("FEA", "F"), ("FEA", "FE"), ("F", "base"), ("EA", "base")]:
            pairs[f"{a}-{b}"] = {
                k: agg(
                    lambda r: r["data"][a][k] - r["data"][b][k],
                    a == "FEA" and b in ("base", "F") and k == "narrow",
                )
                for k in METRICS
            }
        local = {
            a: (
                sum(r["data"][a]["local"] for r in part) / counts["selected"]
                if counts["selected"]
                else None
            )
            for a in ARMS
        }
        return dict(counts=counts, pitch=pitches, means=means, pairs=pairs, selected_narrow=local)

    groups = {
        "focus": collect([r for r in rows if r["sp"] == FOCUS]),
        "others": collect([r for r in rows if r["sp"] != FOCUS]),
        "all": collect(rows),
    }
    summary = dict(
        version=version, focus=FOCUS, group=groups, probes=probe_suite(), cases=len(rows)
    )
    save(dest / "period.json", summary)
    with (dest / "period.csv").open("w", encoding="utf8", newline="") as out:
        w = csv.writer(out)
        axes = list(rows[0]["data"]["base"])
        w.writerow(
            [
                "speaker",
                "uid",
                "arm",
                *rows[0]["counts"],
                *axes,
                *(name + "_" + k for name, _, _ in CRITERIA for k in ("same", "twice", "silent")),
            ]
        )
        for r in rows:
            for a in ARMS:
                w.writerow(
                    [
                        r["sp"],
                        r["uid"],
                        a,
                        *r["counts"].values(),
                        *(r["data"][a][k] for k in axes),
                        *(
                            r["pitch"][name][k]
                            for name, _, _ in CRITERIA
                            for k in ("same", "twice", "silent")
                        ),
                    ]
                )
    for name, g in groups.items():
        print(name, g["counts"], g["pitch"])
        for p in ("FEA-base", "FEA-F"):
            s = g["pairs"][p]["narrow"]
            print(p, np.round([s[k] for k in ("mean", "lo", "hi")], 5))
    for k, v in summary["probes"]["stats"].items():
        print(k, np.round(v["means"], 3))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("record", "verify", "pilot", "restore", "report"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    version = verify(a.task == "record")
    print(version, flush=True)
    if a.task not in ("record", "verify"):
        fold = "pilot" if a.task == "pilot" else "restore"
        jobs = [(r, version) for r in select([fold])]
        if a.task == "report" and any(
            not (ROOT / fold / (r["uid"] + ".json")).exists() for r, _ in jobs
        ):
            raise ValueError("Incomplete")
        rows = list(stream(one, jobs, a.workers))
        report(rows, version, DOCS if fold == "restore" else ROOT / "pilot")
