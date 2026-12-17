"""Convex mixtures over pairs of real period moments. No phase or waveform lookup."""

from __future__ import annotations
import argparse
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from ..c0_dynamics import expected
from ..c0_dynamics.aperture import Target
from ..c0_dynamics.control import clean, load, pack, select, stream, SR, HOP
from ..c0_dynamics.corpus import SPEAKERS, digest, fingerprint
from ..c0_dynamics.feasible import lower
from ..c0_dynamics.moments import CENTERS
from . import labels
from .corpus import CACHE

VERSION = digest(labels.VERSION + fingerprint(__file__) + fingerprint(expected.__file__))
ROOT = CACHE / ("moments-" + VERSION[:14])
TREES = 20
FIELDS = ("feature", "threshold", "left", "right", "values", "energy")
LIMIT = 384


@dataclass(frozen=True)
class Estimate:
    mean: Target
    within: np.ndarray
    between: np.ndarray

    def remove(self, which):
        if which not in ("within", "between", "both"):
            raise ValueError("Unexpected component")
        z = self.within + self.between if which == "both" else getattr(self, which)
        d = self.mean
        return Target(d.db, d.first, d.second - 2 * z)


def combine(db, groups, voiced):
    """Last axis = E[R], E[S], E[R²]. All three use identical nonnegative weights."""
    if groups.ndim != 4 or groups.shape[1:] != (*db.shape, 3) or voiced.shape != (len(db),):
        raise ValueError("Invalid prediction geometry")
    g = np.where(voiced[None, :, None, None], groups, 0.0)
    r, s, e2 = g.mean(0).transpose(2, 0, 1)
    within = np.mean(g[..., 2] - g[..., 0] ** 2, axis=0)
    between = np.var(g[..., 0], axis=0)
    if (
        within.min() < -1e-9
        or np.max(abs(within + between - (e2 - r**2))) > 1e-9
        or np.min(s - lower(r) - 2 * (within + between)) < -1e-8
    ):
        raise ValueError("Invalid mixture of temporal moments")
    return Estimate(Target(db, r, s), within.clip(0), between)


def path(s):
    if s not in SPEAKERS:
        raise ValueError("Unknown calibration speaker")
    return ROOT / (s + ".npz")


def files():
    return [path(s) for s in SPEAKERS]


def design(c):
    """Use the observation aperture to pool power, retaining old 32 ms features as covariates."""
    q = expected.calculate(c)
    j = np.arange(0, len(c.voiced), 2)
    v = c.voiced[j]
    f = c.f0_hz[j].clip(60.0)
    width = np.where(v, (5.5 * SR / f).clip(768, 1536), 768)
    u = np.arange(-6, 7)
    w = (1 + np.cos(2 * np.pi * (HOP * u / width[:, None]).clip(-0.5, 0.5))) ** 2
    w /= w.sum(1, keepdims=True)
    k = (j[:, None] + u).clip(0, len(c.voiced) - 1)
    raw = np.exp(2 * c.log_env) @ expected.INTEGRAL
    pooled = (raw[k] * w[:, :, None]).sum(1)
    anchor = expected.log(pooled)
    tilt = expected.log(raw[j]) - anchor
    old = q.analytic.db[j] - anchor
    periodic = (raw[k] * w[:, :, None] * q.voiced[k, None]).sum(1) / pooled.clip(1.0e-18)

    # Analytic overlap of a Hann window with itself at one and two periods.
    def acf(n):
        x = (n * SR / f / width).clip(0, 1)
        return (1 - x) * (2 + np.cos(2 * np.pi * x)) / 3 + np.sin(2 * np.pi * x) / (2 * np.pi)

    design0 = np.concatenate([q.static[j], q.motion[j]], axis=-1)
    extra = np.stack(
        np.broadcast_arrays(
            tilt.clip(-20.0, 16.0),
            old.clip(-16.0, 16.0),
            periodic,
            CENTERS[None, :],
            CENTERS[None, :] / f[:, None],
            acf(1)[:, None],
            acf(2)[:, None],
            (q.active[j])[:, None],
        ),
        axis=-1,
    )
    return np.concatenate([design0, extra], axis=-1), anchor, q.active[j], v


def energy_gram(x, delta, active, v):
    z = np.concatenate([x, delta.clip(-16.0, 16.0)[..., None]], axis=2)
    groups = []
    for flag in (False, True):
        w = active * (v == flag)
        a = (z * np.sqrt(w / max(w.sum(), 1.0))[:, None, None]).transpose(1, 0, 2).copy()
        groups.append(a.transpose(0, 2, 1) @ a)
    return np.stack(groups)


def train_rows(s):
    features = []
    truth = []
    weights = []
    gram = []
    for r in select(["fit"]):
        if r["sp"] != s:
            continue
        c = load(r)
        x, base, active, v = design(c)
        m = labels.fetch(r)[0]
        gram.append(energy_gram(x, m.db - base, active, v))
        ok = v & (active > 0.3)
        if not ok.any():
            raise ValueError("No active voiced frames in fit")
        # A common row selection and common weights keep the learned mixture convex.
        a = x[ok]
        b = np.stack([m.first[ok], m.second[ok], m.first[ok] ** 2], axis=-1)
        w = active[ok, None] * np.clip(
            (base[ok] - base[ok].max(1, keepdims=True) + 56) / 21, 0.12, 1.0
        )
        weights.append(w.ravel() / w.sum())
        features.append(a.reshape(-1, x.shape[-1]))
        truth.append(b.reshape(-1, 3))
    if len(gram) != 40:
        raise ValueError("Incomplete fit block")
    return (
        np.vstack(features).astype(np.float32),
        np.vstack(truth),
        np.concatenate(weights),
        np.mean(gram, axis=0),
    )


def fit(s):
    if not path(s).exists():
        from sklearn.ensemble import ExtraTreesRegressor
        from threadpoolctl import threadpool_limits

        x, y, w, gram = train_rows(s)
        forest = ExtraTreesRegressor(
            n_estimators=TREES,
            max_features=0.6,
            max_depth=17,
            max_leaf_nodes=LIMIT,
            min_samples_leaf=36,
            random_state=5801,
            n_jobs=1,
        )
        with threadpool_limits(limits=1):
            forest.fit(x, y, sample_weight=w / w.mean())
            check = forest.predict(x)
        shape = (TREES, 2 * LIMIT - 1)
        feature = np.zeros(shape, np.int32)
        threshold = np.zeros(shape, float)
        left = np.broadcast_to(np.arange(shape[1], dtype=np.int32), shape).copy()
        right = left.copy()
        values = np.zeros((*shape, 3))
        for j, tree in enumerate(forest.estimators_):
            t = tree.tree_
            branch = np.flatnonzero(t.children_left >= 0)
            left[j, branch] = t.children_left[branch]
            right[j, branch] = t.children_right[branch]
            feature[j, branch] = t.feature[branch]
            threshold[j, branch] = t.threshold[branch]
            values[j, : t.node_count] = t.value[:, :, 0]
        model = (feature, threshold, left, right, values, gram)
        np.testing.assert_allclose(apply(x, model), check, atol=1.0e-11, rtol=1.0e-11)
        pack(path(s), version=VERSION, sp=s, **dict(zip(FIELDS, model, strict=True)))
    bank(s)
    clean()
    return s


@lru_cache(maxsize=6)
def bank(s):
    with np.load(path(s), allow_pickle=False) as z:
        if set(z.files) != set(FIELDS) | {"version", "sp"} or (str(z["version"]), str(z["sp"])) != (
            VERSION,
            s,
        ):
            raise ValueError("Invalid calibration")
        model = tuple(z[k] for k in FIELDS)
    if not all(np.isfinite(a).all() for a in model):
        raise ValueError("Nonfinite model")
    return model


def apply(x, model):
    feature, threshold, left, right, values, _ = model
    x = np.asarray(x, dtype=np.float32)
    pred = []
    for start in range(0, len(x), 4096):
        batch = x[start : start + 4096]
        i = np.arange(len(batch))
        t = np.arange(TREES)[:, None]
        idx = np.zeros((TREES, len(batch)), dtype=np.int32)
        for _ in range(18):
            mask = batch[i, feature[t, idx]] <= threshold[t, idx]
            child = np.where(mask, left[t, idx], right[t, idx])
            if np.array_equal(child, idx):
                break
            idx = child
        else:
            raise ValueError("Trees exceed registered depth")
        pred.append(values[t, idx].mean(0))
    return np.vstack(pred)


def voices(omit):
    if omit not in (*SPEAKERS, "transfer"):
        raise ValueError("Invalid speaker exclusion")
    return [s for s in SPEAKERS if s != omit]


@lru_cache(maxsize=7)
def ridge(omit):
    gram = np.mean([bank(s)[-1] for s in voices(omit)], axis=0)
    g = gram[..., :-1, :-1]
    diag = np.diagonal(g, axis1=-2, axis2=-1)
    variance = (diag - g[..., 0, :] ** 2 / g[..., 0, 0, None].clip(1.0e-14)).clip(1.0e-4)
    variance[..., 0] = 0
    return np.linalg.solve(
        g + 0.012 * variance[..., None, :] * np.eye(g.shape[-1]), gram[..., :-1, -1:]
    )


def estimate(c, omit):
    x, base, _, voiced = design(c)
    pred = np.einsum("tbd,gbdk->gtbk", x, ridge(omit))[..., 0]
    db = base + np.where(voiced[:, None], pred[1], pred[0]).clip(-10.0, 10.0)
    obs = x.reshape(-1, x.shape[-1])
    groups = np.stack([apply(obs, bank(s)).reshape(*db.shape, 3) for s in voices(omit)])
    return combine(db, groups, voiced)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    for key in stream(fit, SPEAKERS, args.workers):
        print(VERSION[:14], key, flush=True)
