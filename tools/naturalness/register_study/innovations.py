"""W18b. Changing sub-cycle dependence in generated closures and aspiration.

The pulse generator uses the analytic R5.2 source, with an additive angle
whose derivative is a deliberately generated delay. There is no interface
for input waves, input phase tracks, recorded events or their timestamps.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.fft import irfft
from scipy.ndimage import gaussian_filter1d
from scipy.signal import butter, sosfiltfilt
from ..c0_dynamics.control import SR, HOP, clean
from ..c0_dynamics.excitation import HZ
from ..c0_dynamics.feedback import normalize


@dataclass(frozen=True)
class Settings:
    delay: float = 0.0
    pattern: str = "slow"
    strength: float = 0.0
    width: float = 8.0
    noise: str = "single"
    balance: int = 0
    edge: float = 0.0

    def __post_init__(self):
        if (
            not 0 <= self.delay <= 1.5
            or not 0 <= self.strength <= 0.88
            or not 0 <= self.width <= 48
            or self.balance not in (0, 30, 60, 120, 240)
            or not 0 <= self.edge <= 0.8
        ):
            raise ValueError("Invalid excitation")
        if self.pattern not in ("slow", "iid", "plus", "minus", "clock", "island", "drift"):
            raise ValueError("Unknown delay")
        if self.noise not in ("single", "joint", "apart", "all"):
            raise ValueError("Unknown noise")


def hinge(f, center, span):
    u = f - center
    return np.where(u > span, u, np.maximum(u + span, 0.0) ** 2 / (4.0 * span))


# In each of the high bands this function is affine in Hz. Its gradient
# smoothly changes at the edges. DC and Nyquist stay real.
RAMP = np.stack([hinge(HZ, 1530.0, 220.0), hinge(HZ, 3570.0, 300.0)])
RAMP *= (1.0 - np.clip((HZ - 10500.0) / 1500.0, 0, 1) ** 2)[None, :]
RAMP *= -2.0 * np.pi / 1000.0


def delays(seed, size, pattern):
    """Unit RMS per increment in expectation, with symmetric delay controls."""
    if pattern in ("plus", "minus"):
        return np.full((size, 2), 1.0 if pattern == "plus" else -1.0)
    # Stationary Gaussian AR(1), mapped to a bounded uniform marginal.
    from scipy.special import ndtr
    from scipy.signal import lfilter

    z = np.random.default_rng(seed + 222819).standard_normal((size, 2))
    if pattern == "drift":
        # Samples of a random field roughly constant over ten closures.
        u = np.arange(-40, 41)
        h = np.exp(-0.5 * (u / 9.0) ** 2)
        h /= np.sqrt(h @ h)
        v = np.random.default_rng(seed + 222819).standard_normal((size + 80, 2))
        z = np.column_stack([np.convolve(a, h, mode="valid") for a in v.T])
    elif pattern != "iid":
        a = 0.87
        z[1:] *= np.sqrt(1.0 - a * a)
        z = lfilter([1.0], [1.0, -a], z, axis=0)
    return (ndtr(z) - 0.5) * np.sqrt(12.0)


def pulses(src, opts):
    """R5.2 LF pulse evaluation with explicit control of intra-closure delay."""
    import pybot_cyber_larynx._cycles as cyc
    from pybot_singer.performance import source
    from pybot_singer.performance.dispersion import differential

    c = src.control
    size = len(c.voiced) * HOP
    aperture = np.ones(size)
    signal = np.zeros(size + cyc.N_FFT)
    generated = list(cyc._closures(c, np.random.default_rng(src.seed + 89), aperture))
    if not generated:
        return signal[:size], aperture
    times, frame, pitch, weight = (np.concatenate(x) for x in zip(*generated, strict=True))
    poles = cyc.build_auto_poles(c, weight_gain=0.41)
    if opts.pattern == "island":
        timing = (
            np.repeat(
                delays(src.seed, len(generated), "iid"), [len(row[0]) for row in generated], axis=0
            )
            * opts.delay
        )
    else:
        timing = delays(src.seed, len(times), opts.pattern) * opts.delay
    for start in range(0, len(times), 240):
        sl = slice(start, start + 240)
        t, at, f = times[sl], frame[sl], pitch[sl]
        gain = cyc._sample(src.magnitude_h, at)
        delta, phase = source._shape(cyc._sample(c.rd, at), source._MAX_HARM, wide=True)
        partial = np.clip(HZ[None, :] / f[:, None] - 1, 0.0, source._MAX_HARM - 1.00001)
        rows = np.arange(len(at))[:, None]
        index = partial.astype(int)
        w = partial - index
        extra = (1.0 - w) * phase[rows, index] + w * phase[rows, index + 1]
        gain *= np.exp((1.0 - w) * delta[rows, index] + w * delta[rows, index + 1])
        extra += 0.81
        extra += differential(cyc._sample(poles, at), np.broadcast_to(HZ[None, :], gain.shape))
        if opts.delay:
            if opts.pattern == "clock":
                extra[:, 1:-1] += (-2 * np.pi / 1000.0) * timing[sl, 0, None] * HZ[None, 1:-1]
            else:
                extra += timing[sl] @ RAMP
        delay = np.exp(-2j * np.pi / SR * (t - t.astype(int))[:, None] * HZ[None, :])
        response = gain * np.exp(1j * (cyc._minimum_phase(gain) + extra)) * delay
        response[:, 0] = 0.0
        segments = np.roll(irfft(response, axis=1), cyc._HALF, axis=1) * weight[sl, None]
        segments *= cyc._TAPER
        for position, pulse in zip(t.astype(int), segments, strict=True):
            signal[position : position + cyc.N_FFT] += pulse
    return signal[cyc._HALF : cyc._HALF + size], aperture


def scope(c, edge=0.0):
    from scipy.ndimage import distance_transform_edt

    """Soft preference for weak high-band content in non-periodic events."""
    p = np.exp(2.0 * c.log_env)
    hi = p[:, (HZ >= 3500) & (HZ <= 9200)].sum(1)
    lo = p[:, (HZ >= 55) & (HZ < 2650)].sum(1)
    db = 10.0 * np.log10((lo + 1.0e-26) / (hi + 1.0e-26))
    t = np.clip((db + 6.0) / 14.0, 0.0, 1.0)
    # Bias towards unvoiced material within 20 ms of either edge.
    near = (
        np.exp(-0.5 * ((distance_transform_edt(~c.voiced) - 1.0) / 3.5) ** 2)
        if c.voiced.any()
        else 0.0
    )
    d = gaussian_filter1d(
        (~c.voiced) * (1.0 - edge * (1.0 - near)) * (0.3 + 0.7 * t * t * (3.0 - 2.0 * t)),
        0.7,
        mode="nearest",
    )
    return np.interp((np.arange(len(d) * HOP) + 0.5) / HOP - 0.5, np.arange(len(d)), d)


def volatility(seed, strength, width):
    """Log-normal scale with E[g**2]=1 even at boundaries, independently of the carrier."""
    rng = np.random.default_rng(seed + 778925)
    if width < 0.12:
        u = rng.standard_normal(len(strength))
    else:
        n = int(np.ceil(4.0 * width))
        kernel = np.exp(-0.5 * (np.arange(-n, n + 1) / width) ** 2)
        kernel /= np.sqrt(kernel @ kernel)
        u = np.convolve(rng.standard_normal(len(strength) + 2 * n), kernel, mode="valid")
    return np.exp(strength * (u - strength))


def conserve(power, gain, step):
    """Redistribute each cell's energy within a smooth overlapping partition."""
    if not step:
        return gain
    if power.shape != gain.shape or step < 1:
        raise ValueError("Uneven grid")
    pad = (-len(power)) % step
    a = np.pad(power, (0, pad)).reshape(-1, step)
    b = np.pad(power * gain**2, (0, pad)).reshape(-1, step)
    h = np.sin((np.arange(step) + 0.5) * (np.pi / (2.0 * step))) ** 2

    def cells(t):
        return np.r_[t @ (1.0 - h), 0.0] + np.r_[0.0, t @ h]

    before, after = cells(a), cells(b)
    factors = np.divide(before, after, out=np.ones_like(before), where=after > 0)
    local = factors[:-1, None] * (1.0 - h) + factors[1:, None] * h
    out = gain * np.sqrt(local.ravel()[: len(gain)])
    if not np.isclose((power * out**2).sum(), power.sum(), rtol=1.0e-12, atol=1.0e-12):
        raise ValueError("Carrier energy mismatch")
    return out


def air(src, aperture, opts):
    from pybot_cyber_larynx._cycles import _aspiration

    mod = aperture * np.sqrt(1.0 + 0.5 * 0.43**2) - 1.0
    g = np.where(aperture == 1.0, 1.0, (1.0 + 0.66 * mod) / np.sqrt(1.0 + 0.5 * (0.43 * 0.66) ** 2))
    rng = np.random.default_rng(src.seed + 41)
    if opts.noise in ("single", "all") and opts.strength == 0:
        return _aspiration(src.magnitude_n, rng, g)

    def shape(mag, field):
        if opts.balance:
            from copy import deepcopy

            carrier = deepcopy(rng).normal(size=len(g)) * g
            field = conserve(carrier**2, field, opts.balance)
        return _aspiration(mag, rng, g * field)

    support = scope(src.control, opts.edge)
    if opts.noise == "all":
        support.fill(1.0)
    strength = support * opts.strength
    shared = volatility(src.seed, strength, opts.width)
    if opts.noise in ("single", "all"):
        return shape(src.magnitude_n, shared)
    # Two controls use exactly the same carriers and band gains. Only the
    # dependence between the three generated random scales changes.
    masks = [np.clip((HZ - f) / 680.0 + 0.5, 0.0, 1.0) for f in (1530.0, 3570.0)]
    weights = np.stack([1.0 - masks[0], masks[0] - masks[1], masks[1]])
    n = np.zeros_like(aperture)
    for b, mass in enumerate(weights):
        # Small floor prevents changing the phase sharply at a band edge.
        mag = src.magnitude_n * np.sqrt((mass + 1.0e-4) / 1.0003)
        w = (
            shared
            if opts.noise == "joint"
            else volatility(src.seed + 8912 * b, strength, opts.width)
        )
        n += shape(mag, w)
    return n


def finish(src, h, n):
    from pybot_cyber_larynx.core import _add_room_air

    k, cfg = src.control.n_samples, src.cfg
    if h.shape != n.shape or h.size < k:
        raise ValueError("Mismatched source lengths")
    y = h[:k] + n[:k]

    def highpass(x, f, order):
        return sosfiltfilt(butter(order, f, btype="high", fs=SR, output="sos"), x)

    if len(y) > 64:
        if cfg.f0_adaptive_hpf:
            y = highpass(y, src.highpass, 4)
        if cfg.room_air_dbfs is not None:
            y = _add_room_air(y, cfg.room_air_dbfs, src.seed)
            if cfg.room_air_hpf_hz > 0:
                y = highpass(y, cfg.room_air_hpf_hz, 2)
    if not np.isfinite(y).all():
        raise ValueError("Non-finite emission")
    clean()
    return normalize(y)


def render(src, opts):
    h, g = pulses(src, opts)
    return finish(src, h, air(src, g, opts))
