"""Energy landmarks and matched-distribution controls for English unvoiced phones."""

from dataclasses import fields

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.ndimage import gaussian_filter1d

from exp_20_pybot_larynx import HOP, N_FFT, SR
from exp_20_pybot_larynx.clone.probe_english_envelope import log_level

from .m15_lj_data import DB_PER_NEPER


FAMILY = dict.fromkeys(("p", "t", "k"), "stop") | dict.fromkeys(("f", "θ", "s", "ʃ"), "fricative")
MIN_FRAMES = 8
GUARD = 1
PHASE = np.linspace(0., 1., 9)
STRENGTH = .65
CAP_DB = 12.
SHIFT_FRAMES = (-2, -1, 1, 2)
INTERIOR = slice(GUARD, -GUARD)


def envelope_db(ctrl):
    return DB_PER_NEPER * log_level(ctrl.log_env)[:, 0]


def recorded_db(wave, n_frames):
    """Get the energy of the analyzer's 10 ms unvoiced window by Parseval's identity."""
    length = SR // 100
    pad = length // 2
    tail = max(pad, HOP * (n_frames - 1) + length - pad - len(wave))
    windows = sliding_window_view(np.pad(wave, (pad, tail)), length)[::HOP][:n_frames]
    taper = np.hanning(length) ** 2
    centered = windows - windows.mean(axis=1, keepdims=True)
    power = centered ** 2 @ (taper / taper.sum())
    return 10. * np.log10(N_FFT * np.maximum(power, 1e-18))


def landmark(level, family, *, require_contrast=True):
    """Find a stop's sharp rise or a fricative's sustained power peak on the frame clock."""
    smoothed = gaussian_filter1d(level, .65, mode="nearest")
    if family == "stop":
        rise = smoothed[2:] - (smoothed[1:-1] + smoothed[:-2]) / 2.
        peak = 2 + int(np.argmax(rise))
        if require_contrast and (rise[peak-2] < 4. or smoothed[peak] < np.median(smoothed)):
            return None
    else:
        peak = int(np.argmax(smoothed))
        if require_contrast and smoothed[peak] - np.median(smoothed) < 2.:
            return None
    return peak


def longest_unvoiced(voiced):
    edges = np.flatnonzero(np.diff(np.r_[False, ~voiced, False]))
    if not len(edges):
        return 0, 0
    starts, ends = edges[::2], edges[1::2]
    longest = np.argmax(ends - starts)
    return int(starts[longest]), int(ends[longest])


def rank_values(levels, ordering):
    ranked = np.empty_like(levels)
    ranked[np.argsort(ordering, kind="stable")] = np.sort(levels)
    return ranked


def shift_event(level, peak, shift):
    """Move an interior landmark with a monotone warp and restore its exact level histogram."""
    last = len(level) - 1
    if not (0 < peak < last and 0 < peak + shift < last):
        raise ValueError("Cannot shift the landmark beyond the frame window")
    frames = np.arange(len(level), dtype=float)
    clock = np.interp(frames, [0, peak + shift, last], [0, peak, last])
    stretched = np.interp(clock, frames, level)
    result = level.copy()
    result[INTERIOR] = rank_values(level[INTERIOR], stretched[INTERIOR])
    return result


def training_target(level, peak):
    frames = np.arange(len(level))
    anchored = np.interp(PHASE, [0., .5, 1.], [0., peak, frames[-1]])
    return np.r_[np.quantile(level[INTERIOR], PHASE), np.interp(PHASE, frames / frames[-1], level),
                 np.interp(anchored, frames, level), peak / frames[-1]]


def event_order(level, prediction, family):
    """Place one level histogram using four estimates of the phone's energy order."""
    quantiles, uniform, event = prediction[:-1].reshape(3, len(PHASE))
    phase = np.linspace(0., 1., len(level))
    peak = float(np.clip(prediction[-1], phase[1], phase[-2]))
    detected = landmark(level, family)
    acoustic_peak = peak
    if detected is not None and 0 < detected < len(level)-1:
        acoustic_peak = float(phase[detected])
    destination = np.interp(np.linspace(0., 1., len(level[INTERIOR])), PHASE, np.sort(quantiles))
    original = np.sort(level[INTERIOR])
    levels = original + STRENGTH * np.clip(destination - original, -CAP_DB, CAP_DB)
    orders = {
        "histogram": level,
        "uniform": np.interp(phase, PHASE, uniform),
        "event": np.interp(np.interp(phase, [0., peak, 1.], [0., .5, 1.]), PHASE, event),
        "native_anchor": np.interp(np.interp(phase, [0., acoustic_peak, 1.], [0., .5, 1.]), PHASE, event),
    }
    result = {}
    for name, order in orders.items():
        updated = level.copy()
        updated[INTERIOR] = rank_values(levels, order[INTERIOR])
        result[name] = updated
    return result, acoustic_peak


def set_level(ctrl, start, end, old, new):
    ctrl.log_env[start:end] += ((new - old) / DB_PER_NEPER)[:, None]


def verify_histograms(levels):
    first, *rest = levels
    if any(not np.array_equal(np.sort(first), np.sort(level)) for level in rest):
        raise ValueError("Timing controls must retain the same per-phone level values")


def verify_control(base, edited, mask):
    if np.any(base.voiced[mask]):
        raise ValueError("An energy intervention touches voiced frames")
    for attribute in fields(base):
        name = attribute.name
        if name != "log_env" and not np.array_equal(getattr(base, name), getattr(edited, name)):
            raise ValueError(f"Edited control changed {name}")
    if not np.array_equal(base.log_env[~mask], edited.log_env[~mask]):
        raise ValueError("An energy intervention touched frames outside the permitted windows")
    delta = edited.log_env[mask] - base.log_env[mask]
    if not np.allclose(delta, delta[:, :1], rtol=0., atol=1e-12):
        raise ValueError("An energy intervention changed spectral shape")
