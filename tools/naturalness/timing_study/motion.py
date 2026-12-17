"""Separate the involution of SV9 into commuting exchanges and smooth controls."""

from dataclasses import dataclass
import numpy as np

from .base import MASKS, WINDOW, TRANSITION, KINDS, check


def rails(group):
    """Each run has its own involution and a symmetric distance from its edge."""
    g = np.asarray(group)
    check(g.ndim == 1 and len(g) > 0, "One label per frame")
    cuts = np.r_[0, np.flatnonzero(g[1:] != g[:-1]) + 1, len(g)]
    p = np.arange(len(g))
    lo = np.repeat(cuts[:-1], np.diff(cuts))
    hi = np.repeat(cuts[1:] - 1, np.diff(cuts))
    return lo + hi - p, np.minimum(p - lo, hi - p)


def cosine(d):
    x = np.clip((d - (WINDOW - 1)) / TRANSITION, 0.0, 1.0)
    return 0.5 - 0.5 * np.cos(np.pi * x)


@dataclass(frozen=True)
class Layout:
    index: np.ndarray
    distance: np.ndarray
    masks: np.ndarray
    location: np.ndarray
    local: np.ndarray
    local_depth: np.ndarray
    vowel: np.ndarray
    detail: np.ndarray

    def order(self, key):
        check(key in MASKS, "Unknown permutation")
        select = np.asarray([b == "1" for b in key])
        use = np.any(self.masks & select[:, None], axis=0)
        return np.where(use, self.index, np.arange(len(self.index)))


def layout(v, span):
    v = np.asarray(v)
    a = np.asarray(span)
    check(v.ndim == 1 and v.dtype == bool and v.size > 0, "Voicing flags")
    check(
        a.ndim == 2
        and a.shape[1] == 3
        and a.size > 0
        and np.issubdtype(a.dtype, np.integer)
        and a.min() >= 0
        and a.max() <= len(v)
        and np.all(np.diff(a.ravel().astype(int)) >= 0),
        "Non-overlapping syllable landmarks required",
    )
    region = np.full(len(v), -1, dtype=int)
    for n, (on, mid, end) in enumerate(a):
        region[on:mid] = 2 * n
        region[mid:end] = 2 * n + 1
    p, dist = rails(v)
    edge = dist < WINDOW
    same = (region >= 0) & (region == region[p])
    cross = ~edge & ~same
    inside = ~edge & same
    masks = np.stack((edge, cross, inside))
    # Classify mirrored pairs by relation BEFORE giving boundary membership priority.
    relation = np.where(
        (region < 0) | (region[p] < 0),
        0,
        np.where(region // 2 != region[p] // 2, 1, np.where(region != region[p], 2, 3)),
    )
    check(
        np.array_equal(relation[p], relation)
        and np.array_equal(masks[:, p], masks)
        and np.all(masks.sum(0) == 1),
        "Asymmetric partition",
    )
    vowel = v & (region >= 0) & (region % 2 == 1)
    q, depth = rails(np.where(vowel, region, -1))
    keep = vowel & (depth >= WINDOW)
    local = np.where(keep, q, np.arange(len(q)))
    plan = Layout(p, dist, masks, region, local, depth, vowel, relation)
    z = np.arange(len(p))
    for k in MASKS:
        order = plan.order(k)
        check(
            np.array_equal(z, order[order]) and np.array_equal(v[order], v),
            "Not a within-run involution",
        )
    check(
        np.array_equal(local[local], z)
        and np.array_equal(region, region[local])
        and np.array_equal(v, v[local]),
        "Local exchange leaked",
    )
    return plan


def shape_change(x, active):
    w = np.where(active, x, 0.0)
    level = w.sum(1, keepdims=True) / np.maximum(active.sum(1, keepdims=True), 1)
    return np.where(active, w - level, 0.0)


def spectral_norm(x, power, active):
    """Weighted mean squared centred log gain. Common per-frame gains cancel out."""
    centered = shape_change(x, active)
    return float(np.sqrt(np.average(np.mean(centered**2, axis=1), weights=power)))


def match(x, y, power, active):
    a, b = (spectral_norm(z, power, active) for z in (x, y))
    goal = min(a, b)
    if goal <= 1e-14:
        return np.zeros_like(x), np.zeros_like(y)
    return x * (goal / a) if a > b else x, y * (goal / b) if b > a else y


def treatment(d, v, span, power, active):
    check(active.dtype == bool and active.shape == d.shape, "Bad support")
    check(d.ndim == 2 and d.shape[0] == len(v) and np.all(np.isfinite(d)), "Malformed log gains")
    power = np.asarray(power, float).reshape(-1)
    check(
        len(power) == len(v)
        and np.isfinite(power).all()
        and power.min() >= 0
        and power.sum() > 0,
        "Bad power weights",
    )
    g = layout(v, span)
    x = np.arange(len(v))
    r = d[g.index] - d
    w = cosine(g.distance)[:, None]
    edge = r * (1 - w)
    inside = r * w
    inner = d[g.local] - d
    smooth = inner * cosine(g.local_depth)[:, None]
    extra = {"edge": edge, "inside": inside, "rime": inner, "smooth": smooth}
    extra["rim_edge"], extra["rim_inside"] = match(edge, inside, power, active)
    extra["core_inside"], extra["core_rime"] = match(inside, smooth, power, active)
    for a, b in (("rim_edge", "rim_inside"), ("core_inside", "core_rime")):
        check(
            abs(spectral_norm(extra[a], power, active) - spectral_norm(extra[b], power, active))
            < 1e-10,
            "Unmatched energy",
        )
    check(np.allclose(edge + inside, r, rtol=0, atol=1e-12), "Incomplete taper")
    check(
        np.allclose(
            d[g.order("100")][g.order("010")][g.order("001")], d[g.index], atol=0, rtol=0
        ),
        "Noncommuting changes",
    )
    check(np.array_equal(d[g.local][g.local], d), "Failed recovery")
    for k, delta in extra.items():
        check(np.allclose(delta.sum(0), 0, rtol=0, atol=1e-9), "Drifting mean")
        if k not in ("edge", "rim_edge"):
            check(np.all(delta[g.distance < WINDOW] == 0), "Changed run boundary")
        if k in ("rime", "smooth", "core_rime"):
            check(np.all(delta[~g.vowel | (g.local_depth < WINDOW)] == 0), "Changed non-vowel")

    def operation(k):
        if k in MASKS:
            return d[g.order(k)]
        if k == "rime":
            return d[g.local]
        return d + extra[k]

    # Split attempted displacement by control support, independent of any downstream judge.
    change = shape_change(r, active)
    budget = power * np.mean(change**2, axis=1)
    atoms = []
    for i, mask in enumerate(g.masks):
        for j in range(4):
            z = mask & (g.detail == j)
            atoms.append(
                dict(
                    part=i,
                    relation=j,
                    frames=int(z.sum()),
                    moved=int(np.sum(z & (x != g.index))),
                    power=float(power[z].sum()),
                    budget=float(budget[z].sum()),
                )
            )
    actions = {}
    for k in KINDS:
        q = operation(k)
        y = q - d
        c = shape_change(y, active)
        rows = np.sqrt(np.mean(c * c, axis=1))
        motion = np.sqrt(np.mean(np.diff(c, axis=0) ** 2, axis=1))
        boundary = v[1:] != v[:-1]
        actions[k] = dict(
            frames=int((rows > 1e-10).sum()),
            gain_db=spectral_norm(y, power, active) * 20 / np.log(10),
            uniform_db=float(np.sqrt(np.mean(rows**2)) * 20 / np.log(10)),
            max_db=float(rows.max() * 20 / np.log(10)),
            transition_db=(
                float(np.sqrt(np.mean(motion**2)) * 20 / np.log(10)) if len(motion) else 0.0
            ),
            joint_db=(
                float(np.sqrt(np.mean(motion[boundary] ** 2)) * 20 / np.log(10))
                if boundary.any()
                else 0.0
            ),
        )
    meta = dict(
        frames=len(v),
        voiced=int(v.sum()),
        rime=int(g.vowel.sum()),
        rime_moved=int(np.sum(g.local != x)),
        runs=1 + int(np.sum(v[1:] != v[:-1])),
        parts=atoms,
        actions=actions,
    )
    return g, operation, meta
