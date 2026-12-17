"""Fit eight aggregate voice coefficients using enrollment-only synthetic response tests."""

from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import argparse
import csv
import numpy as np
from scipy.signal import sosfiltfilt, butter
from scipy.optimize import lsq_linear

from ..c0_dynamics.control import SR, clean
from ..c0_dynamics.corpus import save, read
from . import corpus, meter, inspection, source, register
from .register import LIMIT, Profile

SPEAKERS = ("welt", "ssb0073")
# Fixed physical scales for robust population averages. Clip aberrant harmonics in dB.
FIELDS = {
    "h1body": (-19.0, 13.0, 2.1),
    "h23body": (-11.0, 14.0, 2.4),
    "h12": (-16.0, 16.0, 1.7),
    "h13": (-18.0, 21.0, 2.1),
    "presence": (-25.0, 0.0, 3.0),
    "edge": (-40.0, 2.0, 3.0),
    "corr_low": (-1.0, 1.0, 0.06),
    "corr_mid": (-1.0, 1.0, 0.065),
    "corr_high": (-1.0, 1.0, 0.085),
}
CONDITIONAL = ("h1body", "h23body", "h12", "h13")
SCALE = dict(
    entire=1.8,
    whole_low=2.2,
    **{k: v[2] for k, v in FIELDS.items()},
    **{"dip_" + k: 1.25 * FIELDS[k][2] for k in CONDITIONAL},
)
PROBE = np.array([1.0, 1.0, 1.0, 1.8, 1.4, 1.0, 0.085, 0.085])
FILTER = butter(2, 36, fs=SR, btype="highpass", output="sos")


def path(sp):
    if sp not in SPEAKERS:
        raise ValueError("No registered enrollment profile")
    return corpus.DOCS / ("profile-" + sp + ".json")


def center(sp):
    if sp not in SPEAKERS:
        raise ValueError("Unsupported target")
    with (corpus.DOCS / "inspection.csv").open(encoding="utf8") as f:
        values = [
            float(r["f50"])
            for r in csv.DictReader(f)
            if r["arm"] == "ref" and r["sp"] == sp and r["part"] == "enroll"
        ]
    if len(values) != len(corpus.rows("enroll", sp)):
        raise ValueError("Mismatched enrollment")
    return float(np.median(values))


def mask(y, hz):
    z = meter.observe(y)
    take = (z.f > 0.62 * hz) & (z.f < 1.65 * hz)
    if not take.any():
        raise ValueError("No measurement in speaker range")
    return z.frames[take], z.f[take]


def measure(y, where, hz):
    mid, f = where
    x = sosfiltfilt(FILTER, y)
    spec = meter.spectrum(x, mid)
    obs = meter.features(spec, f)
    for k, sos in zip(meter.REPEAT[:3], meter.BAND_FILTERS[:3], strict=True):
        obs[k] = meter.correlation(sosfiltfilt(sos, x), mid, f)
    w = register.context(f, hz)
    groups = [float(len(f)), float(np.sum(w)), float(np.sum(1.0 - w))]
    broad = inspection.broad(y)
    out = [broad["entire"], broad["whole_low"]]
    for k, (lo, hi, _) in FIELDS.items():
        out.append(float(np.mean(np.clip(obs[k], lo, hi))))
    for k in CONDITIONAL:
        a = np.clip(obs[k], *FIELDS[k][:2])
        out.extend([float(w @ a), float((1.0 - w) @ a)])
    return np.array([*groups, *out])


def average(matrix):
    a = np.asarray(matrix, float)
    head = a[:, 3:5].mean(0)
    stop = 5 + len(FIELDS)
    # Avoid letting a very long line determine the whole profile.
    weights = np.minimum(a[:, 0], 110.0)
    central = np.average(a[:, 5:stop], axis=0, weights=weights)
    cond = np.sum(a[:, stop:].reshape(len(a), -1, 2), axis=0) / a[:, 1:3].sum(0)
    if np.min(a[:, 1:3].sum(0)) < 12:
        raise ValueError("Not enough register contrast")
    return np.r_[head, central, cond[:, 0] - cond[:, 1]]


@lru_cache(maxsize=4)
def materials(sp, uid, hz):
    r = next(x for x in corpus.rows("enroll", sp) if x["uid"] == uid)
    c = corpus.load(r, True)
    s = source.prepare(c, r["seed"])
    y = source.render(s).normalized
    x = corpus.reference(r)
    where = mask(y, hz)
    # Fixed baseline centers and frequencies for ALL synthetic perturbations.
    return s, where, measure(y, where, hz), measure(x, mask(x, hz), hz)


def case(job):
    sp, uid, hz, values = job
    src, where, base, ref = materials(sp, uid, hz)
    out = []
    for x in values:
        s = register.apply(src, Profile(hz, tuple(x)))
        out.append(measure(source.render(s).normalized, where, hz))
    clean()
    return np.stack([ref, base, *out])


def vector(x):
    if len(x) != len(SCALE):
        raise ValueError("Bad measurement vector")
    return dict(zip(SCALE, map(float, x), strict=True))


def fit(sp, workers=1, rounds=3):
    hz = center(sp)
    items = corpus.rows("enroll", sp)
    if not 1 <= workers <= 8 or not 1 <= rounds <= 5:
        raise ValueError("Invalid calibration parameters")
    x = np.zeros_like(LIMIT)
    scales = np.array(list(SCALE.values()))
    history = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for step in range(rounds + 1):
            inc = PROBE * np.where(x + PROBE <= LIMIT, 1.0, -1.0)
            samples = [x] if step == rounds else [x, *(x + np.diag(inc))]
            results = np.stack(list(pool.map(case, [(sp, r["uid"], hz, samples) for r in items])))
            target, base, here, *variants = [average(m) for m in results.transpose(1, 0, 2)]
            b = (target - here) / scales
            d = float(np.linalg.norm(b))
            entry = dict(profile=Profile(hz, tuple(x)).to_dict(), distance=d, actual=vector(here))
            history.append(entry)
            print(sp, step, round(d, 3), np.round(x, 4), flush=True)
            if step == rounds:
                break
            j = (np.stack(variants) - here).T / inc[None, :] / scales[:, None]
            # Local linear response with a penalty on total coefficient size.
            A = np.vstack([j * LIMIT[None, :], np.eye(len(x)) * 0.58])
            goal = np.r_[b + j @ x, np.zeros_like(x)]
            opt = lsq_linear(A, goal, bounds=(-1.0, 1.0), tol=1e-10)
            if not opt.success:
                raise ValueError("Unsolved linearized response")
            x = 0.20 * x + 0.80 * LIMIT * opt.x
    chosen = min(
        range(len(history)),
        key=lambda k: history[k]["distance"] ** 2
        + 0.58**2
        * np.sum((np.array(list(history[k]["profile"]["parameters"].values())) / LIMIT) ** 2),
    )
    records = dict(
        sp=sp,
        enrollment=[r["source"] for r in items],
        target=vector(target),
        baseline=vector(base),
        sites={"reference": int(results[:, 0, 0].sum()), "synthetic": int(results[:, 1, 0].sum())},
        scales=SCALE,
        history=history,
        selected=chosen,
        profile=history[chosen]["profile"],
    )
    return records


def load(sp):
    z = read(path(sp))
    if (
        z["sp"] != sp
        or z["enrollment"] != [r["source"] for r in corpus.rows("enroll", sp)]
        or z["profile"] != z["history"][z["selected"]]["profile"]
    ):
        raise ValueError("Changed training sources")
    return Profile.from_dict(z["profile"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sp", choices=SPEAKERS)
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    corpus.verify()
    for sp in ([args.sp] if args.sp else SPEAKERS):
        z = fit(sp, args.workers)
        if path(sp).exists():
            if read(path(sp)) != z:
                raise ValueError("Training result changed")
        else:
            save(path(sp), z)
        print(load(sp), flush=True)
