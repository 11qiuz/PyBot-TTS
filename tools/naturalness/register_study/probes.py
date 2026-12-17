"""Open 7+8 development lines, never include the evaluation branch."""

from __future__ import annotations
import argparse
import json
from ..c0_dynamics.corpus import digest, read, save, fingerprint
from ..c0_dynamics.control import stream
from . import panel, corpus, calibrate, stats


def inputs():
    paths = [
        corpus.HERE / (k + ".py")
        for k in (
            "panel",
            "channels",
            "register",
            "calibrate",
            "readout",
            "meter",
            "source",
            "inspection",
            "stats",
            "probes",
        )
    ]
    paths.extend(calibrate.path(sp) for sp in calibrate.SPEAKERS)
    return digest(json.dumps([fingerprint(p) for p in paths]))


def one(job):
    r, tag = job
    if r["part"] != "probe":
        raise ValueError("Only probes")
    p = corpus.CACHE / "probe" / tag / (r["uid"] + ".json")
    if not p.exists():
        save(p, panel.measure(r, tag))
    z = read(p)
    if z["version"] != tag or z["uid"] != r["uid"] or z["source"] != r["source"]:
        raise ValueError("Invalid probe")
    return z


def run(workers):
    tag = inputs()
    rows = [(r, tag) for sp in calibrate.SPEAKERS for r in corpus.rows("probe", sp)]
    result = []
    for rec in stream(one, rows, workers):
        print(rec["uid"], flush=True)
        result.append(rec)
    out = {}
    for sp in calibrate.SPEAKERS:
        records = [r for r in result if r["sp"] == sp]
        out[sp] = stats.describe(
            records,
            (),
            [
                ("joint", b, k)
                for b in ("base", "static", "reverse", "matched", "swap", "anchor")
                for k in records[0]["scores"]["ref"]
            ],
        )
    stats.export("probes", result, dict(version=tag, speakers=out))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=1)
    run(p.parse_args().workers)
