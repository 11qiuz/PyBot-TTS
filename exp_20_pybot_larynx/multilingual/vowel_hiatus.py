"""Preserve separate vowel nuclei across vowel hiatus and cross-lingual V-V boundaries."""
from __future__ import annotations

from collections.abc import Iterator, Sequence

import numpy as np
from scipy.ndimage import gaussian_filter1d

from exp_20_pybot_larynx.arbiter import NEPER_TO_DB
from exp_20_pybot_larynx.larynx.synth import LarynxControl
from exp_20_pybot_larynx.multilingual.schema import PhoneEvent, lookup_ipa_info


def _is_diphthong(ev: PhoneEvent) -> bool:
    return lookup_ipa_info(ev.ipa or ev.allophone).manner == "diphthong"


def _iter_hiatus_spans(
    events: Sequence[PhoneEvent],
    voiced: np.ndarray,
    *,
    generalize: bool = False,
) -> Iterator[tuple[int, int, int, bool]]:
    """Yield `(start, join, stop, is_legacy_strict)` across eligible adjacent vowel pairs."""
    for left, right in zip(events, events[1:]):
        if left.is_pause or right.is_pause:
            continue
        if not (left.is_vowel and right.is_vowel and left.end_fr == right.start_fr):
            continue
        start, join, stop = int(left.start_fr), int(right.start_fr), int(right.end_fr)
        if not (0 <= start < join < stop <= len(voiced) and np.all(voiced[start:stop])):
            continue

        is_legacy = bool(
            left.lang == right.lang == "en"
            and left.word_id
            and left.word_id == right.word_id
            and left.prosody_tag != 1
            and right.prosody_tag == 1
        )
        if is_legacy:
            yield start, join, stop, True
            continue
        if not generalize:
            continue

        is_en_hiatus = bool(
            left.lang == right.lang == "en"
            and left.word_id
            and left.word_id == right.word_id
            and (
                left.prosody_tag == 1
                or right.prosody_tag == 1
                or _is_diphthong(left)
                or _is_diphthong(right)
            )
        )
        is_xling_vv = bool(left.lang != right.lang)
        if is_en_hiatus or is_xling_vv:
            yield start, join, stop, False


def prepare_english_hiatus(
    control: LarynxControl,
    events: Sequence[PhoneEvent],
    *,
    mix: float = 1.0,
    generalize: bool = False,
) -> LarynxControl:
    """Lift a spurious intravocalic level dip before computing the clone transform."""
    out = control
    half_win = max(4, int(round(0.040 * control.sr / max(1, control.hop))))
    for start, join, stop, is_legacy in _iter_hiatus_spans(events, control.voiced, generalize=generalize):
        if is_legacy:
            s_sub, e_sub = start, stop
        else:
            s_sub = max(start, join - half_win)
            e_sub = min(stop, join + half_win)
            if (e_sub - s_sub) < 4 or not (s_sub < join < e_sub):
                continue

        env = control.log_env[s_sub:e_sub]
        db = 10.0 * np.log10(np.maximum(np.mean(np.exp(2.0 * env), axis=1), 1e-18))
        left = (join - s_sub) // 2
        right = (e_sub + join) // 2 - s_sub
        if right <= left:
            continue
        left_level = float(np.median(db[max(0, left - 2) : min(join - s_sub, left + 3)]))
        right_level = float(np.median(db[max(join - s_sub, right - 2) : min(len(db), right + 3)]))
        span = slice(left, right + 1)
        # Allow a natural 2 dB valley and cap the repair at 9 dB.
        floor = np.linspace(left_level, right_level, right - left + 1) - 2.0
        gain = np.clip(floor - db[span], 0.0, 9.0)
        if np.any(gain):
            if out is control:
                out = control.copy()
            out.log_env[s_sub + left : s_sub + right + 1] += mix * gain[:, None] / NEPER_TO_DB
    return out


def _log_rms(env: np.ndarray) -> np.ndarray:
    power = np.exp(2.0 * env)
    return 0.5 * np.log(
        np.maximum(power[:, :1] + power[:, -1:] + 2.0 * power[:, 1:-1].sum(axis=1, keepdims=True), 1e-18)
    )


def preserve_english_hiatus(
    source: LarynxControl,
    cloned: LarynxControl,
    events: Sequence[PhoneEvent],
    *,
    mix: float = 1.0,
    generalize: bool = False,
) -> LarynxControl:
    """Reduce rapid clone-induced envelope jumps across vowel hiatus / cross-lingual V-V boundaries."""
    out = cloned
    sigma = 0.030 * source.sr / max(1, source.hop)
    radius = int(4.0 * sigma + 0.5)  # Full support of the Gaussian, including at utterance edges.
    half_win = max(3, int(round(0.035 * source.sr / max(1, source.hop))))
    for start, join, stop, is_legacy in _iter_hiatus_spans(
        events, source.voiced & cloned.voiced, generalize=generalize
    ):
        if is_legacy:
            s_sub, e_sub = start, stop
            blend = 0.5 * mix
        else:
            # Localized ~+-35 ms junction window + milder weight avoids over-smoothing ECAPA steady nuclei.
            s_sub = max(start, join - half_win)
            e_sub = min(stop, join + half_win)
            if (e_sub - s_sub) < 4:
                continue
            blend = 0.35 * mix

        before, after = max(0, s_sub - radius), min(len(cloned.voiced), e_sub + radius)
        delta = cloned.log_env[before:after] - source.log_env[before:after]
        smooth = gaussian_filter1d(delta, sigma=sigma, axis=0)
        span = slice(s_sub - before, e_sub - before)
        old = cloned.log_env[s_sub:e_sub]
        frames = np.arange(e_sub - s_sub)
        edge = np.minimum(frames, frames[::-1])
        weight = np.minimum(1.0, (edge + 0.5) / 2.0)
        new = old + blend * weight[:, None] * (smooth[span] - delta[span])
        if out is cloned:
            out = cloned.copy()
        out.log_env[s_sub:e_sub] = new + (_log_rms(old) - _log_rms(new))
    return out


def prepare_vowel_hiatus(
    control: LarynxControl,
    events: Sequence[PhoneEvent],
    *,
    mix: float = 1.0,
) -> LarynxControl:
    """Generalized vowel hiatus + cross-lingual V-V boundary level-dip repair."""
    return prepare_english_hiatus(control, events, mix=mix, generalize=True)


def preserve_vowel_hiatus(
    source: LarynxControl,
    cloned: LarynxControl,
    events: Sequence[PhoneEvent],
    *,
    mix: float = 1.0,
) -> LarynxControl:
    """Generalized vowel hiatus + cross-lingual V-V boundary junction smoothing."""
    return preserve_english_hiatus(source, cloned, events, mix=mix, generalize=True)
