"""Formal runtime audio/alignment/spectral calibration utilities (`0.0 MB` ML).

Extracted cleanly from legacy ``probe_*`` / ``verify_*`` research scripts so active
runtime callers (``english_voice.py``, ``zh_output_calibration.py``,
``bilingual_id_common.py``, ``prosody_style.py``, ``unit_selection.py``) have zero
runtime dependency on experimental scripts. All behaviors are bit-equivalent to the
originals, while frozen ``probe_*`` / ``verify_*`` scripts remain untouched on disk.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from exp_20_pybot_larynx import SR
from exp_20_pybot_larynx.clone.arctic_spectral_calibration import (
    ArcticCalibration,
    acoustic_features,
    centered,
)
from exp_20_pybot_larynx.larynx.synth import LarynxControl
from exp_20_pybot_larynx.larynx.synth_v2 import analyze_true_harmonic_env
from exp_v14_fluent_zh_tts.eval_v14 import _rms_norm as rms_norm
from exp_v15_bznsyp_tts.eval_v15 import _dtw_align_path
from exp_v15_bznsyp_tts.index_bznsyp_v15 import _fast_mfcc_and_f0_24k
from exp_v5_eval.metrics import _mel_filterbank


def read_wav_24k(path: Path) -> np.ndarray:
    """Read a mono 24 kHz WAV file as float64 matching ``verify_clone_melcd._read_wav``."""
    from exp_v6_vocoder import vocoder as v6_voc

    x, sr = v6_voc.read_wav_mono(str(path))
    assert sr == SR, f"{path}: sr={sr}"
    return x


def active_slice(x: np.ndarray, start: int | None = None, stop: int | None = None) -> np.ndarray:
    """Trim leading/trailing near-silence with a 20 ms margin."""
    if start is not None and stop is not None:
        return x[start:stop]
    pk = float(np.max(np.abs(x))) if x.size else 0.0
    if pk <= 1e-6:
        return x
    idx = np.where(np.abs(x) >= 0.02 * pk)[0]
    if idx.size == 0:
        return x
    lo, hi = int(idx[0]), int(idx[-1]) + 1
    margin = int(0.02 * SR)
    return x[max(0, lo - margin) : min(len(x), hi + margin)]


def measured_controls(wav: np.ndarray) -> LarynxControl:
    """Extract reference ``LarynxControl`` from 24 kHz audio (``bap_scale=1.0``)."""
    env, pitch, voiced, bap = analyze_true_harmonic_env(wav, bap_scale=1.0)
    return LarynxControl(pitch, voiced, env, bap, n_samples=len(wav))


@dataclass
class FrameMap:
    """Linear-interpolated monotonic DTW frame mapping with voicing consistency mask."""

    lo: np.ndarray
    hi: np.ndarray
    fraction: np.ndarray
    valid: np.ndarray

    def sample(self, field: np.ndarray) -> np.ndarray:
        w = self.fraction if field.ndim == 1 else self.fraction[:, None]
        return (1.0 - w) * field[self.lo] + w * field[self.hi]


def frame_map(dst: LarynxControl, src: LarynxControl, dst_ix: np.ndarray, src_ix: np.ndarray) -> FrameMap:
    """Average positions on a shared DTW path, excluding cross-voicing matches."""
    same = dst.voiced[dst_ix] == src.voiced[src_ix]
    n = len(dst.voiced)
    count = np.bincount(dst_ix[same], minlength=n)
    total = np.bincount(dst_ix[same], weights=src_ix[same], minlength=n)
    pos = total / np.maximum(1, count)
    lo, hi = np.floor(pos).astype(int), np.ceil(pos).astype(int)
    good = (count > 0) & (dst.voiced == src.voiced[lo]) & (dst.voiced == src.voiced[hi])
    return FrameMap(lo, hi, pos - lo, good)


def alignment_features(wav: np.ndarray, ctrl: LarynxControl) -> tuple[np.ndarray, np.ndarray]:
    """Compute 16-D speech+voicing+energy DTW alignment features and active-speech mask."""
    features = _fast_mfcc_and_f0_24k(wav)
    if features["n_fr"] != len(ctrl.voiced):
        raise ValueError("Waveform and control clocks disagree")
    energy = features["p_db"]
    energy = np.clip((energy - np.percentile(energy, 90)) / 12, -4, 0)
    active = energy > -2.5
    cep = features["mfcc16"][:, 1:13]
    if not active.any():
        raise ValueError("No speech to align")
    cep = (cep - np.median(cep[active], axis=0)) / np.maximum(1.0, np.std(cep[active], axis=0))
    voiced = np.where(ctrl.voiced, 1.8, -1.8)
    return np.column_stack([np.clip(cep, -4, 4), voiced, -voiced, energy, -energy]), active


def output_shape(wav: np.ndarray, nframes: int) -> np.ndarray:
    """Measure the audio's log-mel shape on the 5 ms synthesis control clock."""
    width, hop, nfft = 600, 120, 2048
    padded = np.pad(wav, (width // 2, width))
    frames = np.lib.stride_tricks.sliding_window_view(padded, width)[::hop][:nframes]
    assert len(frames) == nframes
    frames = (frames - frames.mean(axis=1, keepdims=True)) * np.hamming(width)
    power = np.abs(np.fft.rfft(frames, n=nfft)) ** 2
    bands = _mel_filterbank(SR, nfft, 40)
    mel = 0.5 * np.log(np.maximum(power @ bands.T, 1e-12))
    return mel - mel[:, :30].mean(axis=1, keepdims=True)


def build_calibration_model(
    studio: Any,
    profile: Any,
    items: dict[tuple[str, str], Any],
    speaker: str,
    ids: Sequence[str],
    objective: str,
    fit: Callable[[list[tuple[np.ndarray, np.ndarray, np.ndarray]]], Any] = ArcticCalibration.fit,
    *,
    read_reference: Callable[[Any], np.ndarray],
    capture: Callable[[Any, Any, Any], tuple[Any, LarynxControl]],
) -> Any:
    """Fit a closed-form ``ArcticCalibration`` model from paired reference/rendered utterances."""
    examples = []
    for i, sid in enumerate(ids):
        item = items[speaker, sid]
        clip, ctrl, *_ = capture(studio, profile, item)
        real = read_reference(item)
        target = measured_controls(real)
        native, active = alignment_features(clip.samples, ctrl)
        observed, _ = alignment_features(real, target)
        a, b = _dtw_align_path(native, observed)
        mapping = frame_map(ctrl, target, a, b)
        keep = mapping.valid & active
        keep[1::2] = False
        if objective == "envelope":
            delta = centered(mapping.sample(target.log_env)) - centered(ctrl.log_env)
        else:
            actual = output_shape(rms_norm(clip.samples, target_dbfs=-20), len(ctrl.voiced))
            wanted = mapping.sample(output_shape(real, len(target.voiced)))
            bank = _mel_filterbank(SR, 2048, 40)
            centers = np.fft.rfftfreq(2048, 1 / SR)[bank.argmax(1)]
            hz = np.fft.rfftfreq(ctrl.n_fft, 1 / SR)
            delta = np.array([np.interp(hz, centers, d) for d in wanted - actual])
        examples.append((acoustic_features(ctrl)[keep], delta[keep], ctrl.voiced[keep]))
        if (i + 1) % 10 == 0:
            print(speaker, "fit", i + 1, "/", len(ids), flush=True)
    return fit(examples)


__all__ = [
    "FrameMap",
    "active_slice",
    "alignment_features",
    "build_calibration_model",
    "frame_map",
    "measured_controls",
    "output_shape",
    "read_wav_24k",
    "rms_norm",
]
