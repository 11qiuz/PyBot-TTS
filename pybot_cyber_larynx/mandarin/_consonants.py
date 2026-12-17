"""Balance unvoiced onsets against the local vowel without moving a closure."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d as smooth
from scipy.special import expit

from .._contour import DB, FREQ, curve, rms_db

_DENTAL = {"s", "z", "c"}
_SIBILANT = _DENTAL | {"sh", "ch", "zh", "x", "q", "j"}
_SONORANT = {"", "m", "n", "l", "r"}
_PRESENCE = curve(
    [0, 1550, 3100, 4490, 6200, 7300, 8600, 11600],
    [0.18, 0.39, 0.72, 0.97, 1.0, 1.0, 0.71, 0.41],
)
# Keep the dental hiss distinct from the broad, lower-frequency /f/ and /h/.
_DENTAL_DB = curve(
    [0, 850, 2450, 3910, 4950, 5960, 6840, 7440, 7850, 8760, 10300, 11980],
    [-2.0, -1.4, -0.4, 0.45, 1.2, 2.1, 3.5, 3.41, 2.56, 0.45, -0.6, -1.1],
)


def _band_db(env, low, high):
    band = env[:, (FREQ >= low) & (FREQ < high)]
    return 10 * np.log10(np.mean(np.exp(2 * band), axis=1).clip(1.0e-12))


def onset_adjustment(control, words, spans):
    """Return the broad burst and dental color adjustments, in dB."""
    voiced = control.voiced
    gain = np.zeros(len(voiced))
    dental = np.zeros_like(gain)
    if not voiced.any() or voiced.all():
        return gain, dental

    level = rms_db(control.log_env)
    relative = level - np.percentile(level[voiced], 76)
    hiss = _band_db(control.log_env, 2850, 8090)
    burst = _band_db(control.log_env, 1800, 7600)
    for word, (start, middle, end) in zip(words, spans, strict=True):
        onset = word["onset"]
        if onset in _SONORANT or end <= middle or middle <= start:
            continue

        # A delayed voicing onset may put up to 20 ms of frication beyond
        # the planned split. Do not move or brighten any part of a vowel.
        at = np.arange(start, min(middle + 4, end))
        at = at[~voiced[at]]
        if len(at) <= 1:
            continue
        vowel = np.arange(middle, end)
        center = vowel[voiced[vowel]]
        anchor = np.percentile(level[center if len(center) else vowel], 73)
        if onset in _DENTAL:
            target = -10.4
        elif onset in _SIBILANT:
            target = -8.4
        elif onset in ("f", "h"):
            target = -16.4
        else:
            target = -16.8

        intensity = (hiss if onset in _SIBILANT else burst)[at]
        peak = np.percentile(intensity, 87)
        active = expit((intensity - peak + 8.0) / 2.6) * expit((relative[at] + 23.0) / 2.0)
        gain[at] = active * np.clip(target - (peak - anchor), -2.8, 6.4)
        if onset in _DENTAL:
            dental[at] = active
    return smooth(gain, 1.0) * ~voiced, smooth(dental, 0.96) * ~voiced


def balance(control, words, spans, *, amount=0.79):
    """Change only the unvoiced release in the supplied working copy."""
    gain, dental = onset_adjustment(control, words, spans)
    if not amount or not (gain.any() or dental.any()):
        return
    at = (gain != 0) | (dental != 0)
    change = gain[at, None] * _PRESENCE + dental[at, None] * _DENTAL_DB
    control.log_env[at] += amount * (DB * change)
