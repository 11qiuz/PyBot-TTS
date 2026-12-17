"""W17. Partition the same-clock spectral discrepancy by voicing agreement and brightness."""

from __future__ import annotations
import numpy as np
from scipy.ndimage import distance_transform_edt
from ..c0_dynamics.control import split, compose, validate
from ..c0_dynamics.excitation import HZ
from . import realign, shadows

LABELS = (
    "snap",
    "raw",
    "free",
    "free_uv",
    "free_v",
    "snap_uv",
    "snap_v",
    "v",
    "uv",
    "bright",
    "dim",
    "match",
    "mismatch",
    "1111",
)


def classify(z):
    c = z.pair.expected
    voiced = c.voiced
    nearest = np.rint(z.position).astype(int)
    agree = voiced == z.text.voiced[nearest]
    bright = brightness(c)
    same = (~voiced) & agree
    miss = (~voiced) & (~agree)
    interior = distance_transform_edt(~voiced) >= 5
    return dict(
        v=voiced,
        uv=~voiced,
        bright=(~voiced) & bright,
        dim=(~voiced) & (~bright),
        match=agree,
        mismatch=~agree,
        vu=voiced & ~agree,
        vv=voiced & agree,
        uu=same,
        uv_miss=miss,
        inner=(~voiced) & interior,
        edge=(~voiced) & ~interior,
        dark_same=(~bright) & same,
        bright_same=bright & same,
        dark_miss=(~bright) & miss,
        bright_miss=bright & miss,
    )


def brightness(c):
    p = np.exp(2.0 * c.log_env)
    return p[:, (HZ >= 3500.0) & (HZ <= 9200.0)].sum(1) > p[:, (HZ >= 55.0) & (HZ < 2650.0)].sum(1)


def commands(z):
    # Pitch, timing, voicing, noise, and overall energy all come from C0 in this experiment.
    p = z.pair
    snap = shadows.splice(p, "1101")
    chosen = split(snap.log_env)[1]
    base = split(z.text.log_env)[1]
    raw = base[np.rint(z.position).astype(int)]
    free = realign.sample(base, z.position)
    e, true = split(p.expected.log_env)
    masks = classify(z)

    def mix(a, b, k):
        return np.where(masks[k][:, None], b, a)

    def ctrl(a):
        u = p.expected.copy()
        u.log_env = compose(e, a)
        if not np.allclose(split(u.log_env)[0], e, atol=1.0e-10, rtol=0.0):
            raise ValueError("Changed energy")
        return validate(u)

    yield "snap", snap
    yield "raw", ctrl(raw)
    yield "free", ctrl(free)
    for flag in ("uv", "v"):
        yield "free_" + flag, ctrl(mix(chosen, free, flag))
    for flag in ("uv", "v"):
        yield "snap_" + flag, ctrl(mix(chosen, true, flag))
    for flag in ("v", "uv", "bright", "dim", "match", "mismatch"):
        yield flag, ctrl(mix(free, true, flag))
    yield "1111", p.expected


def summary(z, truth, ref):
    use = ref[0] > -32.0
    masks = classify(z)
    p = truth
    return {
        k: dict(
            n=int(np.sum(x[::2] & use)),
            fraction=float(np.mean(x[::2][use])),
            power=float(p[x[::2] & use].sum() / p[use].sum()),
        )
        for k, x in masks.items()
    }


def partition(z, ref, measured):
    use = ref[0] > -32.0
    diff = measured[1] - ref[1]
    lv = measured[0] - ref[0]
    cost = np.mean(diff**2, axis=1)
    y = cost[use]
    weights = np.exp(0.2 * np.log(10.0) * ref[0][use] / 2.0)
    sse = {}
    for k, m in classify(z).items():
        keep = m[::2][use]
        sse[k] = float(np.mean(y * keep))
        sse["weighted_" + k] = float(np.sum(weights * y * keep) / np.sum(weights))
        sse["amp_" + k] = float(np.mean(lv[use] ** 2 * keep))
    sse["all"] = float(y.mean())
    sse["weighted_all"] = float(np.sum(weights * y) / np.sum(weights))
    return sse


def explain(scores):
    base = {k: v for k, v in scores["free"].items() if k.startswith("sse_")}
    contributions = {}
    for group, a, b in (
        ("voicing", "v", "uv"),
        ("agreement", "match", "mismatch"),
        ("old", "snap_v", "snap_uv"),
    ):
        origin = scores["free" if group != "old" else "snap"]
        for key, other in ((a, b), (b, a)):
            credit = {
                k: 0.5 * ((origin[k] - scores[key][k]) + (scores[other][k] - scores["1111"][k]))
                for k in base
            }
            contributions[key] = credit
        for k in base:
            if not np.isclose(
                contributions[a][k] + contributions[b][k], origin[k] - scores["1111"][k]
            ):
                raise ValueError("Contributions do not close")
    return contributions
