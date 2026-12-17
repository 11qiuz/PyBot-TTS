"""C1. Compare the generated and measured sounds at the same voiced times."""

from __future__ import annotations
import argparse
import numpy as np
from scipy.signal import sosfiltfilt
from ..c0_dynamics.control import analyse, stream, clean, HOP, SR
from ..c0_dynamics.corpus import read, save
from ..c0_dynamics.render import speech
from . import channels, corpus, inspection, meter, source, stats
from .freeze import lock

ROOT = corpus.CACHE / "alignment"
VOICES = ("welt", "ssb0073", "ssb0005")
PRIMARY = tuple(
    ("base", "ref", k) for k in ("entire", "h1body", "p_mid", "p_high", "q_mid", "q_high")
) + (
    ("comp", "base", "err_h1body"),
    ("comp", "base", "err_entire"),
    ("noise", "base", "err_p_mid"),
    ("noise", "base", "err_p_high"),
    ("cycle", "base", "err_p_mid"),
    ("cycle", "base", "err_p_high"),
)
BANDS = ("low", "mid", "high", "air")


def verify(record=False):
    return lock(
        "alignment",
        {"index": corpus.verify()},
        ("channels", "meter", "source", "inspection", "stats", "alignment"),
        record=record,
        observed=ROOT.exists(),
    )


def select(c):
    # Only the analyzer's pitch labels select centers. No gate on a measured correlation.
    i = np.arange(1, len(c.voiced) - 1, 2)
    i = i[c.voiced[i - 1] & c.voiced[i] & c.voiced[i + 1] & (c.f0_hz[i] >= 62) & (c.f0_hz[i] < 400)]
    if len(i) < 8:
        raise ValueError("Not enough matched centers")
    return i * HOP + HOP // 2, c.f0_hz[i].astype(float)


def matched(y, mid, f):
    z = meter.features(meter.spectrum(y, mid), f)
    out = {
        k: z[k]
        for k in ("h12", "h13", "h1body", "h23body", "h46body", "presence", "edge", "air", "dark")
    }
    for k, sos in zip(BANDS, meter.BAND_FILTERS, strict=True):
        a = sosfiltfilt(sos, y)
        # Local lag search applied to BOTH waves, around the same analysis pitch.
        # Record the second-period correlation at exactly twice the selected lag.
        lag = SR / f
        shift = np.maximum(1, np.rint(0.04 * lag)).astype(int)
        trials = np.rint(lag).astype(int)[None, :] + np.rint(
            np.linspace(-1.0, 1.0, 13)[:, None] * shift
        ).astype(int)
        values = np.stack([meter.correlation(a, mid, SR / u) for u in trials])
        pick = np.argmax(values, axis=0)
        best = trials[pick, np.arange(len(f))]
        out["fixed_" + k] = values[len(values) // 2]
        out["p_" + k] = values.max(0)
        out["q_" + k] = meter.correlation(a, mid, SR / (2 * best))
        out["decay_" + k] = out["p_" + k] - out["q_" + k]
    return out


def summary(y, mid, f, ref, whole):
    obs = matched(y, mid, f)
    d = dict(centers=len(mid))
    for k, x in obs.items():
        d[k] = float(np.mean(x))
        d["err_" + k] = float(np.mean(abs(x - ref[k])))
    for k, x in inspection.broad(y).items():
        d[k] = x
        d["err_" + k] = abs(x - whole[k])
    return d


def one(job):
    r, tag = job
    if r["part"] not in ("enroll", "probe") or r["sp"] not in VOICES:
        raise ValueError("Only open recordings allowed")
    p = ROOT / (r["uid"] + ".json")
    if p.exists():
        rec = read(p)
        if rec["version"] != tag or rec["uid"] != r["uid"] or rec["source"] != r["source"]:
            raise ValueError("Changed matched observations")
        return rec
    ref = corpus.reference(r)
    c = analyse(ref)
    mid, f = select(c)
    target = matched(ref, mid, f)
    whole = inspection.broad(ref)
    src = source.prepare(c, r["seed"])
    x = source.render(src).normalized
    if not np.array_equal(x, speech(c, r["seed"])) or len(ref) != len(x):
        raise ValueError("Incorrect C0")
    scores = {}
    for k, y in dict(
        ref=ref,
        base=x,
        comp=source.render(channels.compensate(src)).normalized,
        noise=source.render(channels.noise(src)).normalized,
        cycle=source.render(channels.cycle(src)).normalized,
        bypass=source.render(src, hp=0, room_hp=0).normalized,
    ).items():
        scores[k] = summary(y, mid, f, target, whole)
    clean()
    out = dict(
        sp=r["sp"], part=r["part"], uid=r["uid"], source=r["source"], scores=scores, version=tag
    )
    save(p, out)
    return out


def run(tag, workers, report=False):
    items = [r for r in corpus.rows() if r["part"] != "eval" and r["sp"] in VOICES]
    if len(items) != 48 or (
        report and any(not (ROOT / (r["uid"] + ".json")).exists() for r in items)
    ):
        raise ValueError("Missing C0 measurements")
    data = []
    for rec in stream(one, [(r, tag) for r in items], workers):
        data.append(rec)
        print(len(data), rec["uid"], flush=True)
    arms = list(data[0]["scores"])
    more = [
        (a, b, k)
        for a, b in [("base", "ref"), *((a, "base") for a in arms[2:])]
        for k in data[0]["scores"]["ref"]
        if (a, b, k) not in PRIMARY
    ]
    out = {}
    for sp in VOICES:
        primary = PRIMARY if sp == "welt" else ()
        extras = more if sp == "welt" else [*PRIMARY, *more]
        out[sp] = stats.describe([r for r in data if r["sp"] == sp], primary, extras)
        for a, d in out[sp]["means"].items():
            print(
                sp,
                a,
                *[
                    round(d[k], 4)
                    for k in ("entire", "h1body", "p_mid", "p_high", "q_mid", "q_high")
                ],
            )
    stats.export("alignment", data, dict(version=tag, speakers=out))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("record", "run", "report", "verify"))
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    tag = verify(args.task == "record")
    print(tag, flush=True)
    if args.task in ("run", "report"):
        run(tag, args.workers, args.task == "report")
