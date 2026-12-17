"""Separate generated closure, air and acoustic cross terms on a common lag."""

from __future__ import annotations
from dataclasses import replace
from unittest.mock import patch
import numpy as np
from scipy.signal import butter, sosfiltfilt
from ..c0_dynamics.control import HOP, SR
from ..register_study import pulse_form as pulse
from ..source_study import ear
from ..segment_study import meters


def components(engine):
    """Use only the current synthetic closure controls to generate the periodic branch."""

    def parts(src, h, n):
        return h

    with patch.object(pulse.iv, "finish", parts):
        return pulse.render(engine)


def fresh(engine):
    """Return a function of a separate air seed. Opening still follows the pulse clock."""
    from pybot_cyber_larynx import _cycles

    src = engine.src
    gate = np.ones(len(src.control.voiced) * HOP)
    p = list(_cycles._closures(src.control, np.random.default_rng(src.seed + 89), gate))
    if not np.array_equal(np.concatenate([row[0] for row in p]), engine.t):
        raise ValueError("Changed closure pattern")
    key, method, n, passes = pulse.budget_test.ARMS["bands"]
    spec = pulse.event_test.ARMS[key]

    def draw(s):
        other = replace(src, seed=s)
        raw = pulse.iv.air(other, gate, spec)
        return pulse.air_budget.adjust(other, raw, mode=method, count=n, passes=passes, gate=gate)

    if not np.array_equal(draw(src.seed), engine.air):
        raise ValueError("Changed air")
    return draw


def filtered(src, h, n):
    """Same linear filtering as the renderer. Omit room noise only in this decomposition."""
    x = np.stack([h, n])[:, : src.control.n_samples]
    if src.cfg.f0_adaptive_hpf:
        x = sosfiltfilt(butter(4, src.highpass, btype="high", fs=SR, output="sos"), x)
    if src.cfg.room_air_dbfs is not None and src.cfg.room_air_hpf_hz > 0:
        x = sosfiltfilt(butter(2, src.cfg.room_air_hpf_hz, btype="high", fs=SR, output="sos"), x)
    return x


def lag_parts(h, n, ids, hz):
    """Exact expansion H-H, N-N, H-N+N-H in the power metric of the mixture."""
    left = HOP * (ids[:, None] + 0.5) + np.arange(-420, 420)[None, :]
    w = np.hanning(840)
    side = SR * 0.5 / hz[:, None]
    padded = np.pad(np.array([h, n]), ((0, 0), (1152, 1152)))

    def at(pos):
        u = pos + 1152
        i = u.astype(int)
        return padded[:, i] * (1.0 - (u - i)) + padded[:, i + 1] * (u - i)

    def dot(x, y):
        return np.sum(x * y * w, axis=1)

    a, b = at(left - side)
    c, d = at(left + side)
    den = np.sqrt(dot(a + b, a + b) * dot(c + d, c + d)).clip(1e-16)
    hh = dot(a, c) / den
    nn = dot(b, d) / den
    hn = (dot(a, d) + dot(b, c)) / den
    if not np.allclose(hh + nn + hn, meters.repeat(h + n, ids, hz), rtol=1e-8, atol=1e-10):
        raise ValueError("Expansion")
    hp = dot(a, a) + dot(c, c)
    npow = dot(b, b) + dot(d, d)
    balance = hp / (hp + npow).clip(1e-16)
    hcor = dot(a, c) / np.sqrt(dot(a, a) * dot(c, c)).clip(1e-16)
    ncor = dot(b, d) / np.sqrt(dot(b, b) * dot(d, d)).clip(1e-16)
    return dict(
        dry=hh + nn + hn,
        hh=hh,
        nn=nn,
        hn=hn,
        balance=balance,
        pure=hcor,
        aspiration=ncor,
        interference=np.abs(hn),
        air_lag=np.abs(nn),
    )


def pitch(y, c, ids, ref):
    p = c.f0_hz[ids]
    f = ear.pitch(y, len(c.voiced), ref)[ids]
    heard = f > 0
    correct = heard & (np.abs(ear.st(p) - ear.st(f)) < 1.5)
    return dict(
        found=float(heard.mean()),
        hit=float(correct.mean()),
        accurate_ms=5 * int(correct.sum()),
        err=float((heard & ~correct).mean()),
    )


def sample(src, span, center, y, h, n):
    c = src.control
    _, a, b = span
    ids = np.flatnonzero(c.voiced[a:b]) + a
    if not len(ids):
        raise ValueError("Missing voiced region")
    f = c.f0_hz[ids]
    row = pitch(y, c, ids, center)
    rep = meters.repeat(y, ids, f)
    split = lag_parts(*filtered(src, h, n), ids, f)
    v = split["dry"]
    return dict(
        **row,
        corr=float(rep.mean()),
        inside=float(np.mean(rep > 0.5)),
        low=float(np.percentile(rep, 20)),
        room=float(np.mean(abs(rep - v))),
        **{k: float(np.mean(z)) for k, z in split.items()},
    )
