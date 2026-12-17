"""Schedule the intervals between successive rimes before regenerating speech."""

from __future__ import annotations
from dataclasses import dataclass, replace
import numpy as np
from scipy.ndimage import gaussian_filter1d
from . import (
    recital as rc,
    inflection as inf,
    articulation,
    loops,
    clocks,
    coherent,
    channels,
    rhythm,
    retime,
    lingual,
    path_length as pl,
    cadence,
    budget_test,
)


@dataclass(frozen=True)
class Timing:
    model: str = "control"
    variation: float = 0.0
    position: str = "aligned"
    keep: bool = False
    guard: bool = False
    inside: float = 0.0
    slack: float = 0.0

    def __post_init__(self):
        if (
            self.position not in ("aligned", "equal", "shuffled", "noise")
            or abs(self.inside) > 1.0
            or not 0.0 <= self.slack <= 0.28
            or not (0 <= self.variation <= 2.0)
        ):
            raise ValueError("Unbounded timing")


DEFAULT = Timing()
TESTS = dict(
    base=None,
    time=Timing("time"),
    phone=Timing("phone"),
    control=DEFAULT,
    joint=Timing("joint"),
    arc=Timing("arc"),
    local=Timing("joint", inside=1.0),
    back=Timing("joint", inside=-1.0),
    equal=Timing(position="equal"),
    swapped=Timing(position="shuffled"),
    random=Timing(position="noise"),
    keep=Timing(keep=True),
    guard=Timing(guard=True),
    stride=Timing(variation=0.32, guard=True),
    bold=Timing(variation=0.48, guard=True, keep=True),
    ease=Timing(variation=0.17, guard=True, slack=0.15),
    held=Timing(variation=0.17, guard=True, slack=0.15, keep=True),
)


@dataclass(frozen=True)
class Basis:
    state: object
    dry: object
    wave: np.ndarray
    data: object
    ids: np.ndarray
    mark: np.ndarray
    grid: np.ndarray


def basis(c, s, w, b):
    a, src, y, obs = clocks.prepare(c, s, w, b)
    data = loops.Reading(obs, a.t)
    ids, m = pl.intervals(w, a.t, len(obs))
    return Basis(a, src, y, data, ids, m, cadence.grid(a.scale, c.voiced))


def adjust(w, basis, mode, s):
    start = basis.ids
    m = basis.mark
    d = np.diff(m)[start].astype(float)
    work = np.ones(len(basis.grid))
    if not len(d):
        return work
    # The geometric predictors are distinct experimental arms. The
    # deployable control estimate uses text and the current duration only.
    context, curves = pl.describe(w, basis.data, start, mode.model)
    pred, steps = pl.load()[mode.model].predict(context, curves)
    pre, post = coherent.numbering(w)
    focus = m[start + 1]
    if mode.variation:
        # Keep the relative mean of a clause close to the original. Widen
        # within-group contrast only when an actual group exists.
        groups = np.cumsum(pre == 0)[start]
        for g in np.unique(groups):
            where = groups == g
            u = np.log(pred[where])
            pred[where] *= np.exp((u - u.mean()).clip(-0.36, 0.36) * mode.variation)
    r = (pred / d).clip(0.68, 1.34)
    # Avoid inventing long new pauses. Leave existing long intervals alone.
    blend = 0.88 * channels.fade((68.0 - d) / 16.0)
    rate = 1.0 + blend * (r - 1.0)
    if mode.guard:
        mix = channels.fade((4.3 - post[start]) / 3.5)
        lower = np.minimum(1.08, np.maximum(0.87, (26.0 + 5.0 * mix) / d))
        rate = (1.0 - mix) * rate + mix * np.maximum(rate, lower)
    if mode.slack:
        final = channels.fade((5.55 - post[start]) / 2.4)
        strength = final * channels.fade((52.0 - d) / 15.0)
        room = 1.0 + strength * mode.slack
        rate = np.maximum(rate, 1.0 - 0.08 * (1.0 - final) + mode.slack * strength)
        rate = np.where(final > 0.98, np.maximum(rate, room), rate)
    line = float(rate @ d)
    if mode.position == "equal":
        rate[:] = line / d.sum()
    if mode.position == "shuffled":
        rate = np.roll(rate, len(rate) // 2)
    if mode.position == "noise":
        rate = np.exp(
            np.clip(np.random.default_rng(s + 14342).normal(0.0, 0.17, len(rate)), -0.37, 0.37)
        )
    target = d.sum() if mode.keep else line
    rate = rate * (target / (rate @ d))
    for j, (a, h, f) in enumerate(zip(m[start], focus, rate, strict=True)):
        if mode.inside:
            v = steps[j]
            x = np.arange(h - a) + 0.5
            u = 1.0 + mode.inside * (v - v.mean()) * len(v) / (pred[j] / 32.0)
            z = np.interp(x, (np.arange(len(v)) + 0.5) * len(x) / len(v), u.clip(0.62, 1.52))
            work[a:h] = f * z / z.mean()
        else:
            work[a:h] = f
    return gaussian_filter1d(work, 1.85, mode="nearest").clip(0.54, 1.50)


def slope(w, basis, mode, s):
    prior = basis.state.scale
    if mode is None or not len(basis.ids):
        return prior
    factor = adjust(w, basis, mode, s)
    # Integrate in W28 time, then return to the unwarped R5.2 clock.
    x = np.arange(len(factor) + 1.0)
    target = np.interp(
        np.r_[0.0, np.cumsum(prior)] * len(factor) / prior.sum(), x, np.r_[0.0, np.cumsum(factor)]
    )
    result = (np.diff(target) * prior.sum() / len(factor)).clip(0.31, 2.98)
    if mode.keep:
        result = rhythm.rescale(result, prior.sum())
    elif mode.position != "aligned":
        total = slope(w, basis, replace(mode, position="aligned"), s).sum()
        result = rhythm.rescale(result, total)
    return result


def rebuild(c, s, w, b, scale, p=rc.BASE):
    """Re-evaluate controls at a prescribed, linguistically consistent speed."""
    u = retime.apply(c, scale)
    t = lingual.project(b, c, scale)
    q = rc.ap.source(u, w, t)
    e = rc.expression.predict(u, w, t)
    x = rc.ap.realize(u, rc.spoken.step(q, p.move), rc.ap.Gains(1.0, 0.0, 0.0, 0.42))
    x = rc.expression.pitch(x, e, p.pitch)
    x, e = rc.pf.phonation(w, t, x, e, p)
    a = rc.pf.settle(rc.body.excitation(x, s, "welt"), w, t, p)
    src = rc.expression.apply(a, e, p.release, p.exhale)
    _, obs = articulation.first(src, t, w)
    return inf.Stage(u, t, src, scale, obs, inf.pr.extract(w, obs))


def generate(c, s, w, b, state, key):
    mode = TESTS[key] if isinstance(key, str) else key
    scale = slope(w, state, mode, s)
    if np.array_equal(scale, state.state.scale):
        return state.state, state.dry, state.wave
    a = rebuild(c, s, w, b, scale)
    src = inf.adjusted(a, w, inf.TRIALS["base"])
    y = budget_test.render(src, "bands")
    return a, src, y
