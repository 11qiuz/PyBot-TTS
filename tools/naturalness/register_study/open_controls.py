"""Numeric C0 commands for open tests and enrollment. No evaluation access."""

from __future__ import annotations
import argparse
import numpy as np
from ..c0_dynamics.control import analyse, validate, pack, KEYS, ANALYSIS, stream
from . import corpus


def path(r):
    if r["part"] not in ("enroll", "probe") or r["sp"] not in corpus.VOICES[:3]:
        raise ValueError("This cache is only for enrollment or open probes")
    return corpus.CACHE / "labels" / (r["uid"] + ".npz")


def load(r):
    from exp_20_pybot_larynx.larynx.synth import LarynxControl

    with np.load(path(r), allow_pickle=False) as f:
        if (
            set(f.files) != set(KEYS) | {"analysis", "source", "n"}
            or str(f["source"]) != r["source"]
            or str(f["analysis"]) != ANALYSIS
        ):
            raise ValueError("Unknown C0 calibration input")
        return validate(LarynxControl(**{k: f[k] for k in KEYS}, n_samples=int(f["n"])))


def extract(r):
    dest = path(r)
    if not dest.exists():
        c = analyse(corpus.reference(r))
        payload = {k: getattr(c, k) for k in KEYS}
        pack(dest, source=r["source"], analysis=ANALYSIS, n=c.n_samples, **payload)
    return r["uid"], load(r).n_samples


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    corpus.verify()
    items = [r for r in corpus.rows() if r["part"] != "eval" and r["sp"] in corpus.VOICES[:3]]
    for a in stream(extract, items, args.workers):
        print(*a, flush=True)
