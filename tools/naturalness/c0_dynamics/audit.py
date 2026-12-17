"""Post hoc checks on the fitted harmonic grid. No new synthesis or extra fit."""

from __future__ import annotations

import argparse
import csv
import numpy as np

from .coherence import interior
from .control import DB, clean, level, load, select, stream
from .corpus import DOCS, read, save
from .domain_study import text_summary
from .encoding import truncate
from .excitation import HZ
from .lattice import approximate
from .moment_study import version
from .public import Example, load_public, examples
from .readout import rms
from .stats import summarize


def project(r):
    if isinstance(r, Example):
        c = load_public(r, verify_pcm=True)
        sp, group, uid = r.sp, r.corpus, r.uid
    else:
        c = load(r)
        sp, group, uid = r["sp"], r["fold"], r["uid"]
    ix = interior(c)
    v = c.voiced
    d = level(c.log_env) / DB
    stats = {}
    fails = []
    # 256 exceeds the maximum N for all admitted voiced frequencies.
    full = approximate(c, 256)
    diff = np.max(np.abs(full.log_env - c.log_env), axis=1)
    mismatch = (diff > 1e-8) & v
    if group == "reserve":
        for j in np.flatnonzero(mismatch):
            fails.append(
                dict(
                    uid=uid,
                    frame=int(j),
                    db=float(d[j]),
                    pitch=float(c.f0_hz[j]),
                    range=float(np.ptp(c.log_env[j])),
                    error=float(diff[j]),
                )
            )
    mid = (HZ >= 400) & (HZ <= 3200)
    for method, q in [
        ("full", full),
        ("h40", approximate(c, 40)),
        ("h64", approximate(c, 64)),
        ("d40", truncate(c, 40)),
        ("d64", truncate(c, 64)),
    ]:
        u = (q.log_env - c.log_env)[ix] / DB
        stats[method] = rms(u)
        stats[method + "_mid"] = rms(u[:, mid])
    stats["pitch"] = float(np.median(c.f0_hz[ix]))
    stats["mismatch_rate"] = float(mismatch[ix].mean())
    clean()
    return dict(
        sp=sp,
        corpus=group,
        uid=uid,
        sites=int(ix.sum()),
        voiced=int(v.sum()),
        mismatch=int(mismatch.sum()),
        failed=fails,
        stats=stats,
    )


def summary(rows, text):
    info = dict(
        utterances=len(rows),
        sites=sum(r["sites"] for r in rows),
        voiced=sum(r["voiced"] for r in rows),
        mismatch=sum(r["mismatch"] for r in rows),
        failed=[k for r in rows for k in r["failed"]],
    )
    for name in rows[0]["stats"]:
        if text:
            v = text_summary(rows, [r["stats"][name] for r in rows])
        else:
            v = summarize(
                {
                    sp: [r["stats"][name] for r in rows if r["sp"] == sp]
                    for sp in sorted(set(r["sp"] for r in rows))
                }
            )
        info[name] = v
    return info


def influence(joint):
    out = {}
    for key in (
        "h40_measured-h64_inferred",
        "d40_measured-d64_inferred",
        "dynamic-base",
        "period_joint-joint",
    ):
        metrics = {}
        for k in ("fine", "repeat1", "pitch_far"):
            v = joint["contrasts"][key][k]["by_speaker"]
            metrics[k] = {s: float(np.mean([w for t, w in v.items() if t != s])) for s in v}
        out[key] = metrics
    return out


def run(workers):
    tag = version()
    result = read(DOCS / "joint.json")
    if result["version"] != tag:
        raise ValueError("Joint results unavailable")
    rows = list(stream(project, [*select(["reserve"]), *examples()], workers))
    ans = dict(
        joint=tag,
        omit=influence(result),
        reserve=summary([r for r in rows if r["corpus"] == "reserve"], False),
        text=summary([r for r in rows if r["corpus"] != "reserve"], True),
    )
    save(DOCS / "audit.json", ans)
    keys = list(rows[0]["stats"])
    with (DOCS / "audit.csv").open("w", encoding="utf8", newline="") as f:
        fields = ["corpus", "sp", "uid", "sites", "voiced", "mismatch"]
        w = csv.writer(f)
        w.writerow([*fields, *keys])
        for r in rows:
            w.writerow([*(r[k] for k in fields), *(r["stats"][k] for k in keys)])
    for group in ("reserve", "text"):
        v = ans[group]
        print(group, v["voiced"], v["mismatch"], [round(v[k]["mean"], 5) for k in keys])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=1)
    run(p.parse_args().workers)
