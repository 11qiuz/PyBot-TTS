"""W11. Quantify slips from snapping levels to a voicing-compatible time index."""

from __future__ import annotations
import argparse
import numpy as np
from scipy.fft import rfft
from scipy.ndimage import maximum_filter1d
from scipy.spatial.distance import cdist
from ..c0_dynamics.control import HOP, DB, level, stream, clean
from ..c0_dynamics.render import speech
from ..c0_dynamics.public import pcm_hash
from ..c0_dynamics.corpus import read, save
from . import oracle, corpus, realign, prosody_test, stats, meter, readout, comparison
from .freeze import lock

NAME = "interruption"
ROOT = corpus.CACHE / NAME
TESTS = (
    ("unsnap", "0010", "command"),
    ("unsnap", "0010", "jump"),
    ("mono", "0010", "jump"),
    ("smooth", "0010", "jump"),
    ("smooth", "0010", "excess"),
    ("smooth", "0010", "c0_jump"),
    ("smooth", "0010", "change"),
    ("near", "elsewhere", "jump"),
    ("link", "smooth", "jump"),
    ("pitch", "0010", "jump"),
    ("air", "0010", "jump"),
    ("slowfix", "slow", "jump"),
)
PAIRS = tuple((k, "0010") for k in realign.LABELS if k != "0010") + (
    ("near", "elsewhere"),
    ("link", "smooth"),
    ("smooth", "mono"),
    ("meanfix", "mean"),
    ("reversefix", "reverse"),
    ("slowfix", "slow"),
)


def verify(record=False):
    return lock(
        NAME,
        {"previous": prosody_test.verify()},
        ("realign", "heard", "interruption"),
        record=record,
        observed=ROOT.exists(),
        extras=tuple(
            corpus.DOCS / (k + ".json") for k in ("heard", "oracle_bands", "oracle_events")
        ),
    )


def profile(y, n, real=False):
    # Power in a 20 ms aperture sliding every 5 ms. C0 is delayed by half a hop.
    t = np.arange(n) * HOP + (0 if real else HOP // 2)
    width = 4 * HOP
    x = np.pad(np.asarray(y, float), (width // 2, width // 2 + 2 * HOP))[
        t[:, None] + np.arange(width)
    ]
    p = abs(rfft(x * np.hanning(width), n=readout.NFFT)) ** 2 @ readout.BANK
    db = meter.db(p.sum(1))
    h = np.percentile(db, 90)
    color = np.maximum(meter.db(p) - db[:, None], -48.0)
    return db - h, color


def pairs(z, t):
    # Match on properties of the recording only, permitting reuse.
    level_ref = t[0]
    v = z.pair.expected.voiced.astype(float)
    alive = np.maximum(level_ref[1:], level_ref[:-1]) > -29.0
    jumps = z.event & alive
    src = np.flatnonzero(jumps)
    far = np.flatnonzero(alive & ~maximum_filter1d(z.event, size=9))
    if len(src) < 2 or len(far) < 3:
        raise ValueError("No controls")
    f = np.column_stack(
        (
            4 * v[1:],
            4 * v[:-1],
            level_ref[1:] / 9,
            level_ref[:-1] / 9,
            np.diff(level_ref) / 4,
            np.arange(len(alive)) / len(alive),
        )
    )
    d = cdist(f[src], f[far], "euclidean")
    j = np.argmin(d, axis=1)
    return (
        src,
        far[j],
        dict(
            events=int(z.event.sum()),
            active=len(src),
            away=len(far),
            controls=len(np.unique(j)),
            dist=float(np.mean(d[np.arange(len(j)), j])),
            back=int(np.sum(np.diff(z.pair.index)[src] < 0)),
        ),
    )


def signal(c, y, z, ref, c0, ref10, hits, other):
    n = len(c.voiced)
    out = oracle.metric(ref10, oracle.analysis(y, n), z.pair)
    q = profile(y, n)
    err = np.diff(q[0] - ref[0])
    p = np.diff(q[0] - c0[0])
    shape = np.diff(q[1] - ref[1], axis=0)
    actual = level(c.log_env) / DB
    truth = level(z.pair.expected.log_env) / DB
    delta = np.diff(actual - truth)
    rms = readout.rms
    out.update(
        command=rms(delta[hits]),
        away=rms(delta[other]),
        jump=rms(err[hits]),
        matched=rms(err[other]),
        excess=rms(err[hits]) - rms(err[other]),
        c0_jump=rms(p[hits]),
        c0_matched=rms(p[other]),
        spectral=rms(shape[hits]),
        full=rms(shape[hits] + err[hits, None]),
        relation=rms((np.diff(q[0], n=2) - np.diff(ref[0], n=2))),
        worst=float(np.max(abs(err[hits]))),
        flash=float(np.max(abs(np.diff(q[0])[hits]))),
        abs_jump=float(np.mean(abs(np.diff(q[0])[hits]))),
        abs_ref=float(np.mean(abs(np.diff(ref[0])[hits]))),
        dose=rms(actual - (level(z.pair.mapped.log_env) / DB)),
    )
    return out


def one(job):
    r, m, tag, report = job
    if r not in oracle.selected() or m not in oracle.METHODS:
        raise ValueError("Invalid pair")
    dest = ROOT / m / (r["uid"] + ".json")
    if not dest.exists() and not report:
        z = realign.make(r, m)
        n = len(z.event) + 1
        ref = corpus.reference(r)
        target = profile(ref, n, True)
        hits, other, info = pairs(z, target)
        match = profile(speech(z.pair.expected, r["seed"]), n)
        ref10 = oracle.analysis(ref, n, True)
        scores = {}
        hashes = {}
        prev = read(corpus.DOCS / ("oracle_" + m + ".json"))["pcm"][r["uid"]]
        for k, c in realign.controls(z):
            y = speech(c, r["seed"])
            hashes[k] = pcm_hash(y)
            if k in ("0010", "1111", "0110", "slow", "mean", "reverse") and prev[k] != hashes[k]:
                raise ValueError("Prior control changed")
            scores[k] = signal(c, y, z, target, match, ref10, hits, other)
        if tuple(scores) != realign.LABELS:
            raise ValueError("Missing branches")
        clean()
        save(
            dest,
            dict(
                uid=r["uid"],
                sp=r["sp"],
                part=r["part"],
                source=r["source"],
                version=tag,
                method=m,
                quality=info,
                scores=scores,
                hashes=hashes,
            ),
        )
    u = read(dest)
    if (r["source"], tag, r["uid"], r["part"], m) != tuple(
        u[k] for k in ("source", "version", "uid", "part", "method")
    ):
        raise ValueError("Changed cases")
    return u


def run(tag, workers, report):
    jobs = [(r, m, tag, report) for m in oracle.METHODS for r in oracle.selected()]
    data = {k: [] for k in oracle.METHODS}
    for row in stream(one, jobs, workers):
        data[row["method"]].append(row)
        print(row["method"], row["uid"], flush=True)
    for m, rows in data.items():
        if len(rows) != 19:
            raise ValueError("Incomplete")
        out = comparison.describe(rows, TESTS if m == "bands" else (), PAIRS)
        out["quality"] = {u["uid"]: u["quality"] for u in rows}
        stats.export(NAME + "_" + m, rows, out)
        for a, b, k in TESTS:
            z = out["contrasts"][a + "-" + b][k]
            print(m, a, b, k, *[round(z[j], 3) for j in ("mean", "lo", "hi", "negative")])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("record", "verify", "run", "report"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    tag = verify(a.task == "record")
    print(tag, flush=True)
    if a.task in ("run", "report"):
        run(tag, a.workers, a.task == "report")
