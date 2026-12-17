"""Disentangle the clock, turbulence and room seeds of the frozen speech renderer."""

from __future__ import annotations
from dataclasses import replace
from copy import copy
import numpy as np
from scipy.signal import butter, sosfiltfilt

from ..c0_dynamics.control import SR, clean
from ..c0_dynamics.excitation import Emission, prepare
from ..c0_dynamics.feedback import Filter, normalize, LENGTH, WINDOW
from ..c0_dynamics.aperture import add
from ..c0_dynamics.intervention import pad


def render(src, *, air_seed=None, room_seed=None, hp=None, room_hp=None):
    from pybot_cyber_larynx._cycles import _periodic, _aspiration
    from pybot_cyber_larynx.core import _add_room_air

    c, cfg = src.control, src.cfg
    air_seed = src.seed if air_seed is None else air_seed
    room_seed = src.seed if room_seed is None else room_seed
    high = src.highpass if hp is None else hp
    low = cfg.room_air_hpf_hz if room_hp is None else room_hp
    if not (0 <= high <= 250 and 0 <= low <= 250):
        raise ValueError("Unsupported filter edge")
    h, g = _periodic(
        c, np.random.default_rng(src.seed + 89), src.magnitude_h, phase_offset=0.81, dispersion=0.41
    )
    mod = g * np.sqrt(1 + 0.5 * 0.43**2) - 1.0
    g = np.where(g == 1.0, 1.0, (1.0 + 0.66 * mod) / np.sqrt(1.0 + 0.5 * (0.43 * 0.66) ** 2))
    n = _aspiration(src.magnitude_n, np.random.default_rng(air_seed + 41), g)
    h, n = h[: c.n_samples], n[: c.n_samples]
    y = h + n

    def highpass(x, f, order):
        return sosfiltfilt(butter(order, f, btype="high", fs=SR, output="sos"), x)

    if len(y) > 64:
        if cfg.f0_adaptive_hpf and high > 0:
            y, h, n = (highpass(u, high, 4) for u in (y, h, n))
        if cfg.room_air_dbfs is not None:
            room = _add_room_air(y, cfg.room_air_dbfs, room_seed)
            n = n + (room - y)
            y = room
            if low > 0:
                y, h, n = (highpass(u, low, 2) for u in (y, h, n))
    if not np.allclose(h + n, y, rtol=1e-8, atol=1e-8) or not np.isfinite(y).all():
        raise ValueError("Source separation changed the result")
    clean()
    return Emission(h, n, y, normalize(y))


def mixed(q, c, src, air_seed, room_seed):
    """The parent holds the matching internally generated closure clock."""
    if q.core.seed != src.seed:
        raise ValueError("Incompatible clock")
    out = render(src, air_seed=air_seed, room_seed=room_seed)
    z = copy(q)
    z.core = copy(q.core)
    z.core.output = out
    b = Filter(out.periodic, out.air, c.f0_hz, z.core.origin)
    z.core.bank = b
    norm = add(np.broadcast_to(WINDOW**2, b.pos.shape), b.pos, b.samples, LENGTH)
    z.air_edge = (b.den - norm) * out.air
    if air_seed == room_seed == src.seed:
        for k in ("periodic", "air", "total", "normalized"):
            if not np.array_equal(getattr(q.core.output, k), getattr(out, k)):
                raise ValueError("Seed split failed to reproduce original synthetic channels")
    return z


def pair(c, seed, delta):
    a = prepare(pad(c), seed)
    return a, replace(a, seed=seed + delta)
