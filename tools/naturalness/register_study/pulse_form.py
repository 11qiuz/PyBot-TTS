"""W30. Factor the generated pulse into amplitude and analytic angle terms.

This module only takes generated controls. The noise and all closure times are
held fixed. It has no API for a microphone signal or recorded phase information.
"""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.fft import irfft
from ..c0_dynamics.control import SR, HOP
from ..c0_dynamics.excitation import HZ
from . import innovations as iv, budget_test, event_test, air_budget


@dataclass(frozen=True)
class Form:
    source: float = 1.0
    offset: float = 0.81
    tract: float = 1.0
    poles: float = 1.0

    def __post_init__(self):
        if not np.all(np.isfinite(self.params)) or max(abs(self.params)) > 4.5:
            raise ValueError("Unbounded pulse form")

    @property
    def params(self):
        return np.array([self.source, self.offset, self.tract, self.poles])


BASE = Form()
FORMS = dict(
    base=BASE,
    neutral=Form(offset=0.0),
    turn=Form(offset=-0.81),
    no_lf=Form(source=0.0),
    half_lf=Form(source=0.5),
    back_lf=Form(source=-1.0),
    no_tract=Form(tract=0.0),
    half_tract=Form(tract=0.5),
    back_tract=Form(tract=-1.0),
    no_poles=Form(poles=0.0),
    minimum=Form(source=0.0, offset=0.0, poles=0.0),
    even=Form(source=0.0, offset=0.0, poles=0.0, tract=0.0),
    back=Form(source=-1.0, offset=-0.81, tract=-1.0, poles=-1.0),
)


@dataclass(frozen=True)
class Engine:
    src: object
    t: np.ndarray
    at: np.ndarray
    f: np.ndarray
    weight: np.ndarray
    gain: np.ndarray
    delta: np.ndarray
    minimum: np.ndarray
    pole_shift: np.ndarray
    air: np.ndarray


def build(src, air="base"):
    import pybot_cyber_larynx._cycles as cyc
    from pybot_singer.performance import source
    from pybot_singer.performance.dispersion import differential

    c = src.control
    aperture = np.ones(len(c.voiced) * HOP)
    parts = list(cyc._closures(c, np.random.default_rng(src.seed + 89), aperture))
    if not parts:
        raise ValueError("No pulses")
    t, at, f, weight = (np.concatenate(v) for v in zip(*parts, strict=True))
    gain = cyc._sample(src.magnitude_h, at)
    tilt, phi = source._shape(cyc._sample(c.rd, at), source._MAX_HARM, wide=True)
    part = (HZ[None, :] / f[:, None] - 1.0).clip(0.0, source._MAX_HARM - 1.00001)
    j = part.astype(int)
    rows = np.arange(len(at))[:, None]
    frac = part - j

    def sample(v):
        return (1.0 - frac) * v[rows, j] + frac * v[rows, j + 1]

    delta = sample(phi)
    gain *= np.exp(sample(tilt))
    minimum = cyc._minimum_phase(gain)
    poles = cyc.build_auto_poles(c, weight_gain=0.41)
    shift = differential(cyc._sample(poles, at), np.broadcast_to(HZ[None, :], gain.shape))
    key, mode, count, passes = budget_test.ARMS[air]
    cfg = event_test.ARMS[key]
    if cfg.delay:
        raise ValueError("Not a pure excitation control")
    n = iv.air(src, aperture, cfg)
    n = air_budget.adjust(src, n, mode=mode, count=count, passes=passes, gate=aperture)
    return Engine(src, t, at, f, weight, gain, delta, minimum, shift, n)


def angle(engine, form):
    # Interpolate the LF excess relative to pi. At zero strength this is a constant
    # polarity flip of every harmonic. Keep the exact old arithmetic in the base arm.
    if form.source == 1.0:
        value = engine.delta.copy()
    else:
        value = np.pi + form.source * (engine.delta - np.pi)
    value += form.offset
    value += form.poles * engine.pole_shift
    return form.tract * engine.minimum + value


def render(engine, form=BASE):
    import pybot_cyber_larynx._cycles as cyc

    a = engine
    n = cyc.N_FFT
    h = np.zeros(len(a.air) + n)
    shift = angle(a, form)
    for i in range(0, len(a.t), 240):
        sel = slice(i, i + 240)
        t = a.t[sel]
        tick = t.astype(int)
        delay = np.exp(-2j * np.pi / SR * (t - tick)[:, None] * HZ[None, :])
        response = a.gain[sel] * np.exp(1j * shift[sel]) * delay
        response[:, 0] = 0.0
        wave = np.roll(irfft(response, axis=1), cyc._HALF, axis=1) * a.weight[sel, None]
        wave *= cyc._TAPER
        for pos, pulse in zip(tick, wave, strict=True):
            h[pos : pos + n] += pulse
    return iv.finish(a.src, h[cyc._HALF : cyc._HALF + len(a.air)], a.air)
