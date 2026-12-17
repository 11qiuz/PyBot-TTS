"""Where do command-to-output changes in vocal intensity enter?

All components are in dB. Adjacent model stages telescope. The final stage
contains every effect not accounted for by the quasi-static approximation.
No phase, waveform or residual is passed to a synthesis control.
"""

from __future__ import annotations
from dataclasses import replace
import numpy as np
from scipy.ndimage import distance_transform_edt
from ..c0_dynamics.control import DB, level, HOP, SR
from ..c0_dynamics.power import integral, harmonic_sum, HZ
from . import channels, source

WIDTH = 6 * HOP


def db(p):
    return 10.0 * np.log10(np.clip(p, 1e-24, None))


def actual(y, n, w=WIDTH):
    start = np.arange(n) * HOP + HOP // 2
    a = np.pad(y, (w // 2, w // 2 + HOP))[start[:, None] + np.arange(w)]
    weight = np.hanning(w) ** 2
    return db((a * a) @ (weight / weight.sum()))


def average(p, w=WIDTH):
    # Expected power sampled in the same windows as actual(), under linear interpolation.
    shape = (np.arange(w) + 0.5 - w // 2) / HOP
    shifts = np.arange(-(w // (2 * HOP)), w // (2 * HOP) + 1)
    weight = np.hanning(w) ** 2 @ np.maximum(1 - abs(shape[:, None] - shifts), 0.0)
    return np.convolve(np.pad(p, len(shifts) // 2, mode="edge"), weight / weight.sum(), "valid")


def active(c):
    intensity = level(c.log_env) / DB
    v = (
        c.voiced
        & (intensity > np.percentile(intensity, 92) - 22)
        & (c.f0_hz > 63)
        & (c.f0_hz < 190)
    )
    # Require two neighbours on either side, also at recording ends.
    mask = distance_transform_edt(np.r_[False, v, False])[1:-1] >= 3
    if mask.sum() < 5:
        raise ValueError("Too few stable voiced positions")
    return mask


def detune(src, delta):
    c = src.control.copy()
    c.f0_hz[c.voiced] = np.maximum(55.5, c.f0_hz[c.voiced] * np.exp2(float(delta) / 12))
    if c.f0_hz[c.voiced].min() < 55:
        raise ValueError("Pitch outside range")
    return replace(src, control=c)


def predict(src):
    from pybot_singer.performance import source as singer

    c = src.control
    v = c.voiced
    f = c.f0_hz[v]
    h = src.magnitude_h[v]
    noise = src.magnitude_n
    g = np.exp(-DB * channels.loss(src, np.clip(HZ, 1, SR / 2 - 0.1)))
    g[0] = 0.0
    tilt = singer._shape(c.rd[v], singer._MAX_HARM, wide=True)[0]
    x = np.clip(HZ[None, :] / f[:, None] - 1, 0, tilt.shape[1] - 1.000001)
    j = x.astype(int)
    r = np.arange(len(x))[:, None]
    lf = np.exp(tilt[r, j] + (x - j) * (tilt[r, j + 1] - tilt[r, j]))
    pre = integral(noise**2)
    pre[v] += integral(h * h)
    shaped = integral(noise**2)
    shaped[v] += integral((h * lf) ** 2)
    post = integral((noise * g) ** 2)
    full = post.copy()
    post[v] += integral((h * lf * g) ** 2)
    full[v] += harmonic_sum(h * g, f, tilt)
    return dict(pre=pre, lf=shaped, hp=post, comb=full)


def bound(c, src):
    # Compare two slightly different clocks with exactly the same magnitude fields.
    a, b = detune(src, -0.8), detune(src, 0.8)
    use = active(c)

    def effect(u):
        p = predict(u)
        y = source.render(u).total
        return np.stack([actual(y, len(use)), db(average(p["comb"])), db(average(p["hp"]))], 1)

    delta = (effect(b) - effect(a))[use]
    obs, model, cont = delta.T

    def rms(x):
        return float(np.mean(x * x) ** 0.5)

    return dict(
        measured=rms(obs),
        sampled=rms(model),
        integrated=rms(cont),
        error_comb=rms(obs - model),
        error_continuous=rms(obs - cont),
        delta_error=rms(obs - model) - rms(obs - cont),
        excess=float(np.mean((obs - cont) ** 2 - (obs - model) ** 2)),
        corr=float(np.corrcoef(obs, model)[0, 1]),
    )


def track(c, src):
    use = active(c)
    out = source.render(src)
    g = level(c.log_env) / DB
    pred = dict(polish=np.exp(2 * level(src.control.log_env)), **predict(src))
    stages = {"target": g, "window": db(average(np.exp(2 * DB * g)))}
    stages.update({k: db(average(m)) for k, m in pred.items()})
    stages["output"] = actual(out.total, len(use))
    names = list(stages)
    x = np.stack(list(stages.values()), 1)[use]
    x -= x.mean(0)
    gap = x[:, -1] - x[:, 0]
    step = np.diff(x, axis=1)
    # Allocate variance by inner product, without assuming uncorrelated processes.
    credit = np.mean(gap[:, None] * step, axis=0)
    if not np.isclose(credit.sum(), np.mean(gap**2)):
        raise ValueError("Lost variance")

    def rms(a):
        return float(np.mean(a * a) ** 0.5)

    d = dict(n=int(use.sum()), gap=rms(gap))
    for j, k in enumerate(names):
        d[k] = rms(x[:, j])
        d["remaining_" + k] = rms(x[:, -1] - x[:, j])
        if j:
            d["sd_" + k] = rms(step[:, j - 1])
            d["credit_" + k] = float(credit[j - 1])
            d["fraction_" + k] = float(credit[j - 1] / np.mean(gap**2))
    return d
