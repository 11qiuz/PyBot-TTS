"""Preserve separate vowel nuclei across stressed English hiatus in a cloned voice."""
from __future__ import annotations

from collections.abc import Iterator, Sequence

import numpy as np
from scipy.ndimage import gaussian_filter1d

from exp_20_pybot_larynx.arbiter import NEPER_TO_DB
from exp_20_pybot_larynx.larynx.synth import LarynxControl
from exp_20_pybot_larynx.multilingual.schema import PhoneEvent


def _stressed_hiatus(
    events: Sequence[PhoneEvent], voiced: np.ndarray,
) -> Iterator[tuple[int, int, int]]:
    for left, right in zip(events, events[1:]):
        if not (left.lang == right.lang == "en" and left.word_id and left.word_id == right.word_id
                and left.is_vowel and right.is_vowel and left.prosody_tag != 1 and right.prosody_tag == 1
                and left.end_fr == right.start_fr):
            continue
        start, join, stop = left.start_fr, right.start_fr, right.end_fr
        if 0 <= start < join < stop <= len(voiced) and np.all(voiced[start:stop]):
            yield start, join, stop


def prepare_english_hiatus(
    control: LarynxControl, events: Sequence[PhoneEvent], *, mix: float = 1.0,
) -> LarynxControl:
    """Lift a spurious intravocalic level dip before computing the clone transform."""
    out = control
    for start, join, stop in _stressed_hiatus(events, control.voiced):
        env = control.log_env[start:stop]
        db = 10.0 * np.log10(np.mean(np.exp(2.0 * env), axis=1))
        left = (join - start) // 2
        right = (stop + join) // 2 - start
        left_level = np.median(db[max(0, left - 2):min(join - start, left + 3)])
        right_level = np.median(db[max(join - start, right - 2):min(len(db), right + 3)])
        span = slice(left, right + 1)
        # Allow a natural 2 dB valley and cap the repair at 9 dB.
        floor = np.linspace(left_level, right_level, right - left + 1) - 2.0
        gain = np.clip(floor - db[span], 0, 9.0)
        if np.any(gain):
            if out is control:
                out = control.copy()
            out.log_env[start + left:start + right + 1] += mix * gain[:, None] / NEPER_TO_DB
    return out


def _log_rms(env: np.ndarray) -> np.ndarray:
    power = np.exp(2.0 * env)
    return 0.5 * np.log(power[:, :1] + power[:, -1:] + 2.0 * power[:, 1:-1].sum(axis=1, keepdims=True))


def preserve_english_hiatus(
    source: LarynxControl, cloned: LarynxControl, events: Sequence[PhoneEvent], *, mix: float = 1.0,
) -> LarynxControl:
    """Reduce rapid changes introduced by the final timbre transform on the two vowels."""
    out = cloned
    sigma = 0.030 * source.sr / source.hop
    radius = int(4.0 * sigma + 0.5)  # Full support of the Gaussian, including at utterance edges.
    for start, _, stop in _stressed_hiatus(events, source.voiced & cloned.voiced):
        before, after = max(0, start - radius), min(len(cloned.voiced), stop + radius)
        delta = cloned.log_env[before:after] - source.log_env[before:after]
        smooth = gaussian_filter1d(delta, sigma=sigma, axis=0)
        span = slice(start - before, stop - before)
        old = cloned.log_env[start:stop]
        frames = np.arange(stop - start)
        edge = np.minimum(frames, frames[::-1])
        weight = np.minimum(1.0, (edge + 0.5) / 2.0)
        new = old + (0.5 * mix) * weight[:, None] * (smooth[span] - delta[span])
        if out is cloned:
            out = cloned.copy()
        out.log_env[start:stop] = new + (_log_rms(old) - _log_rms(new))
    return out
