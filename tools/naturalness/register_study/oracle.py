"""W4a. Factor attribution on the same-utterance clock, including two alignment rules."""

from __future__ import annotations
import argparse
import numpy as np
from scipy.fft import rfft
from ..c0_dynamics.control import HOP, clean, stream
from ..c0_dynamics.render import speech
from ..c0_dynamics.corpus import save, read
from ..c0_dynamics.public import pcm_hash
from . import corpus, readout, shadows, decompose, stats, meter, open_controls, validation
from .freeze import lock

ROOT = corpus.CACHE / "oracle"
METHODS = ("bands", "events")
CENTERS = readout.MIDS
SIDE = np.array([True if x < 3850 else False for x in CENTERS])
MAIN = tuple(
    (a, b, k)
    for a, b, k in (
        ("0010", "1101", "joint"),
        ("0010", "1101", "trusted"),
        ("0010", "1101", "change"),
        ("0010", "1101", "level"),
        ("vowel", "below", "joint"),
        ("vowel", "upper", "joint"),
        ("vowel", "friction", "joint"),
        ("slow", "fast", "joint"),
        ("smooth", "detail", "joint"),
        ("0010", "reverse", "joint"),
        ("0010", "mean", "joint"),
        ("0010", "reverse", "change"),
    )
)


def verify(record=False):
    return lock(
        "oracle",
        {"w123": validation.verify()},
        ("oracle", "decompose", "shadows", "open_controls"),
        record=record,
        observed=ROOT.exists(),
        extras=tuple(open_controls.path(r) for r in selected()),
    )


def selected():
    return [r for r in corpus.rows(sp="welt") if r["part"] != "eval"]


def analysis(y, n, real=False):
    t = np.arange(0, n, 2) * HOP + (0 if real else HOP // 2)
    width = 720
    x = np.pad(np.asarray(y, float), (width // 2, width // 2 + HOP))[t[:, None] + np.arange(width)]
    p = abs(rfft(x * np.hanning(width), n=readout.NFFT)) ** 2 @ readout.BANK
    level = meter.db(np.sum(p, 1))
    high = np.percentile(level, 90.0)
    level -= high
    # Separate level and spectral composition. The floor is relative to the current frame.
    shape = np.maximum(-48.0, meter.db(p) - (level + high)[:, None])
    return level, shape


def metric(ref, obs, p):
    a, h = ref
    b, k = obs
    use = a > -32.0
    trusted = p.valid[::2] & use
    v = p.expected.voiced[::2] & use
    if min(trusted.sum(), v.sum()) < 3:
        raise ValueError("Insufficient aligned sites")

    def rms(x):
        if not x.size:
            raise ValueError("No valid signal")
        return float(np.sqrt(np.mean(x * x)))

    lev = b - a
    color = k - h
    both = lev[:, None] + color
    joints = use[2:] & use[:-2]
    return dict(
        joint=rms(both[use]),
        trusted=rms(both[trusted]),
        level=rms(lev[use]),
        color=rms(color[use]),
        voiced=rms(color[v]),
        core=rms(color[v][:, SIDE]),
        change=rms((both[2:] - both[:-2])[joints]),
        motion=rms((color[2:] - color[:-2])[joints]),
    )


def one(job):
    r, method, tag, report = job
    if r not in selected() or method not in METHODS:
        raise ValueError("Unexpected oracle item")
    dest = ROOT / method / (r["uid"] + ".json")
    if dest.exists() or report:
        z = read(dest)
        if (
            z["source"] != r["source"]
            or z["version"] != tag
            or z["method"] != method
            or z["uid"] != r["uid"]
        ):
            raise ValueError("Stale oracle record")
        return z
    p = shadows.pair(r, method)
    n = len(p.expected.voiced)
    ref = analysis(corpus.reference(r), n, True)
    scores = {}
    hashes = {}
    for name, c in decompose.interventions(p):
        y = speech(c, r["seed"])
        scores[name] = metric(ref, analysis(y, n), p)
        hashes[name] = pcm_hash(y)
    if hashes["1111"] != pcm_hash(speech(p.expected, r["seed"])) or hashes["0000"] != pcm_hash(
        speech(p.mapped, r["seed"])
    ):
        raise ValueError("Endpoint mismatch")
    clean()
    z = dict(
        uid=r["uid"],
        part=r["part"],
        sp=r["sp"],
        source=r["source"],
        version=tag,
        method=method,
        quality=p.info,
        scores=scores,
        pcm=hashes,
    )
    save(dest, z)
    return z


def report_group(data, method, tag):
    if len(data) != 19:
        raise ValueError("Incomplete oracle group")
    if any(z["method"] != method for z in data):
        raise ValueError("Mixed methods")
    cols = data[0]["scores"]["0000"]
    others = [(k, "0000", m) for k in data[0]["scores"] if k != "0000" for m in cols]
    primary = MAIN if method == "bands" else ()
    out = stats.describe(data, primary, [*others, *(MAIN if not primary else ())])
    out.update(
        version=tag,
        method=method,
        quality={z["uid"]: z["quality"] for z in data},
        pcm={z["uid"]: z["pcm"] for z in data},
    )
    stats.export("oracle_" + method, data, out)
    effects = [dict(z, scores=decompose.credits(z["scores"])) for z in data]
    contributions = stats.describe(
        effects, (), [("shape", k, m) for k in ("pitch", "power", "noise") for m in cols]
    )
    contributions.update(version=tag, method=method)
    stats.export("attribution_" + method, effects, contributions)
    print(method, {k: round(d["joint"], 3) for k, d in contributions["means"].items()}, flush=True)


def run(tag, workers, report):
    jobs = [(r, m, tag, report) for m in METHODS for r in selected()]
    data = {k: [] for k in METHODS}
    for z in stream(one, jobs, workers):
        data[z["method"]].append(z)
        print(z["method"], z["uid"], flush=True)
    for a, b in zip(*data.values(), strict=True):
        if a["pcm"]["1111"] != b["pcm"]["1111"]:
            raise ValueError("Different C0")
    for m, group in data.items():
        report_group(group, m, tag)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("record", "verify", "run", "report"))
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    tag = verify(args.task == "record")
    print(tag, flush=True)
    if args.task in ("run", "report"):
        run(tag, args.workers, args.task == "report")
