"""Static impulse measurements of a pulse generated entirely from controls."""

from __future__ import annotations
import numpy as np
from scipy.fft import irfft
from ..c0_dynamics.control import SR, DB
from ..c0_dynamics.excitation import HZ
from ..register_study import channels
from . import peaks


def lf(c, rows):
    from pybot_singer.performance import source

    delta, phase = source._shape(c.rd[rows], source._MAX_HARM, wide=True)
    pos = (HZ[None, :] / c.f0_hz[rows, None] - 1.0).clip(0.0, source._MAX_HARM - 1.00001)
    return peaks.linear_sample(delta, pos), peaks.linear_sample(phase, pos)


def measure(src, rows, k=2):
    """Freeze one set of parameters. Read exact Fourier values at arbitrary harmonics.

    The rendering engine uses moving closure instants. This is a stationary
    thought experiment at a whole-sample epoch, with all phase terms computed anew.
    """
    from pybot_cyber_larynx import _cycles as cyc
    from pybot_singer.performance.dispersion import differential

    n = cyc.N_FFT
    c = src.control
    poles = cyc.build_auto_poles(c, weight_gain=0.41)[rows]
    tilt, turn = lf(c, rows)
    gain = src.magnitude_h[rows] * np.exp(tilt)
    angle = (
        cyc._minimum_phase(gain)
        + turn
        + 0.81
        + differential(poles, np.broadcast_to(HZ, gain.shape))
    )
    response = gain * np.exp(1j * angle)
    response[:, 0] = 0.0
    impulse = np.roll(irfft(response, axis=1), n // 2, axis=1) * cyc._TAPER
    hz = c.f0_hz[rows, None] * np.arange(1, k + 1)
    if hz.max() >= SR / 2.0 - peaks.STEP:
        raise ValueError("Invalid harmonic")
    sample = np.arange(n) - n // 2
    # Direct evaluation avoids conflating another grid interpolation with the decoder.
    values = []
    for start in range(0, len(rows), 96):
        block = slice(start, start + 96)
        basis = np.exp(-2j * np.pi / SR * sample[None, None, :] * hz[block, :, None])
        values.append(np.abs(np.einsum("ij,ikj->ik", impulse[block], basis)))
    grid = peaks.linear_sample(gain, hz / peaks.STEP)
    direct = np.concatenate(values)
    if not np.all(np.isfinite(direct)) or min(grid.min(), direct.min()) <= 0.0:
        raise ValueError("Nonpositive computed amplitudes")
    return dict(
        shaped=np.log(grid) / DB,
        stationary=np.log(direct) / DB,
        filtered=np.log(direct) / DB - channels.loss(src, hz),
    )
