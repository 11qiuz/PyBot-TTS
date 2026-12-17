"""W61b. Synthetic room drive and analytic vocal tract pole controls on the event clock."""

from __future__ import annotations
from dataclasses import replace
import math
import numpy as np
from scipy.fft import irfft
from scipy.signal import butter, lfilter, sosfiltfilt
from ..c0_dynamics.control import SR, clean
from ..c0_dynamics.excitation import HZ
from ..c0_dynamics.feedback import normalize
from ..register_study import pulse_form as pf
from ..harmonic_study.performance import interp
from . import event_noise as en


def poles(base, z, grid):
    """Retain tract coordinates. Phase is newly computed from analytic poles."""
    import pybot_cyber_larynx._cycles as cyc
    from pybot_singer.performance.dispersion import differential

    locations = cyc.build_auto_poles(base.src.control, weight_gain=0.41)
    track = interp(locations, grid.pos)
    shift = differential(cyc._sample(track, z.at), np.broadcast_to(HZ[None, :], z.gain.shape))
    return replace(z, pole_shift=shift)


def high(x, hz, order):
    return sosfiltfilt(butter(order, hz, btype="high", fs=SR, output="sos"), x)


def before_room(z):
    import pybot_cyber_larynx._cycles as cyc

    n = cyc.N_FFT
    h = np.zeros(len(z.air) + n)
    shift = pf.angle(z, pf.BASE)
    for i in range(0, len(z.t), 240):
        sel = slice(i, i + 240)
        t = z.t[sel]
        tick = t.astype(int)
        delay = np.exp(-2j * np.pi / SR * (t - tick)[:, None] * HZ[None, :])
        response = z.gain[sel] * np.exp(1j * shift[sel]) * delay
        response[:, 0] = 0.0
        wave = np.roll(irfft(response, axis=1), cyc._HALF, axis=1) * z.weight[sel, None]
        wave *= cyc._TAPER
        for pos, pulse in zip(tick, wave, strict=True):
            h[pos : pos + n] += pulse
    k = z.src.control.n_samples
    y = h[cyc._HALF : cyc._HALF + k] + z.air[:k]
    if len(y) > 64 and z.src.cfg.f0_adaptive_hpf:
        y = high(y, z.src.highpass, 4)
    return y


def finish(src, y, *, cells=None):
    """Only called internally with a newly emitted signal from before_room."""
    from pybot_cyber_larynx.core import _add_room_air

    cfg = src.cfg
    if len(y) > 64 and cfg.room_air_dbfs is not None:
        if cells is None:
            y = _add_room_air(y, cfg.room_air_dbfs, src.seed)
        else:
            w = cells.white(src.seed + 991, 4)[: len(y)]
            pink = lfilter(
                [0.049922035, -0.095993537, 0.050612699, -0.004408786],
                [1.0, -2.494956002, 2.017265875, -0.522189400],
                w,
            )
            pink /= math.sqrt(float(np.mean(pink * pink)) + 1.0e-18)
            rms = math.sqrt(float(np.mean(y * y)) + 1.0e-18)
            y = y + (rms * (10.0 ** (cfg.room_air_dbfs / 20.0))) * pink
        if cfg.room_air_hpf_hz > 0:
            y = high(y, cfg.room_air_hpf_hz, 2)
    if not np.isfinite(y).all():
        raise ValueError("Invalid room")
    clean()
    return normalize(y)


def render(base, item, z, grid):
    return finish(item.src, before_room(poles(base, z, grid)), cells=en.Cells.make(base, item))
