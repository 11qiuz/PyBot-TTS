"""Shared plumbing for the BDL/RMS bilingual identity test.

The question is narrow: with plenty of reference audio from one reader, does the
rule-based English renderer put the right identity into a sentence it has never seen?
Two numbers are compared per sentence, per speaker:

  own    distance from the render to that speaker's real recording of the same words
  swapped distance from the render to the OTHER speaker's real recording of the same words

The words are identical by construction (Arctic prompt index), so text and duration
are not free to explain a difference; only the voice is.

Scoring is spectral-shape only. Nothing here measures naturalness, and no score in
this module may be reported as "sounds more human".
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from exp_20_pybot_larynx import SR

REPO = Path(__file__).resolve().parent.parent.parent
OUT = REPO / "exp_20_pybot_larynx" / "samples" / "bdl_rms_bilingual"
SPEAKERS = ("bdl", "rms")
N_MELS = 40
MEL_FMIN, MEL_FMAX = 80.0, 7600.0
N_LLD = 24  # cepstral coefficients used for the shape distance


def load_manifest() -> dict:
    return json.loads((OUT / "manifest.json").read_text(encoding="utf8"))


def load_split() -> dict:
    return json.loads((OUT / "split.json").read_text(encoding="utf8"))


def by_key(manifest: dict) -> dict[str, dict]:
    """(speaker, sentence) -> item."""
    return {(it["speaker"], it["sentence"]): it for it in manifest["items"]}


def items(manifest: dict, speaker: str, split: str) -> list[dict]:
    return sorted((it for it in manifest["items"]
                   if it["speaker"] == speaker and it["split"] == split),
                  key=lambda r: r["sentence"])


def read_wav_24k(path: str | Path) -> np.ndarray:
    """Read a wav as float32 mono at 24 kHz.

    Arctic ships 16 kHz audio while this repo's analyser runs at 24 kHz, so the
    resampling is done here explicitly with the same polyphase filter the project
    uses elsewhere, rather than letting a mismatched rate reach the analyser.
    """
    import wave
    from math import gcd

    from scipy.signal import resample_poly

    with wave.open(str(path), "rb") as w:
        sr = w.getframerate()
        ch = w.getnchannels()
        raw = w.readframes(w.getnframes())
    x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    if sr != SR:
        g = gcd(int(SR), int(sr))
        x = resample_poly(x, SR // g, sr // g).astype(np.float32)
    return x


def active_region(x: np.ndarray) -> np.ndarray:
    """Trim to the speech span so silence cannot dominate the distance."""
    from exp_20_pybot_larynx.clone.verify_clone_melcd import _active_slice
    return _active_slice(np.asarray(x, dtype=np.float64), None, None)


def _mel_filterbank(sr: int = SR, n_fft: int = 1024, n_mels: int = N_MELS) -> np.ndarray:
    """Triangular mel filterbank, built once and cached by the caller."""
    def hz_to_mel(f):
        return 2595.0 * np.log10(1.0 + f / 700.0)

    def mel_to_hz(m):
        return 700.0 * (10.0 ** (m / 2595.0) - 1.0)

    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    edges = mel_to_hz(np.linspace(hz_to_mel(MEL_FMIN), hz_to_mel(MEL_FMAX), n_mels + 2))
    fb = np.zeros((n_mels, len(freqs)), dtype=np.float64)
    for i in range(n_mels):
        lo, mid, hi = edges[i], edges[i + 1], edges[i + 2]
        left = (freqs - lo) / max(1e-9, mid - lo)
        right = (hi - freqs) / max(1e-9, hi - mid)
        fb[i] = np.clip(np.minimum(left, right), 0.0, None)
    return fb


_FB_CACHE: dict[int, np.ndarray] = {}


def mel_logspec(x: np.ndarray, sr: int = SR, n_fft: int = 1024, hop: int = 240) -> np.ndarray:
    """Log-mel spectrogram of the active region, per-frame mean removed.

    Removing the per-frame mean makes the distance blind to overall level and to
    simple broadband gain, so it compares spectral *shape* (the part that carries
    vocal-tract identity) rather than loudness.
    """
    if n_fft not in _FB_CACHE:
        _FB_CACHE[n_fft] = _mel_filterbank(sr, n_fft)
    fb = _FB_CACHE[n_fft]
    y = np.asarray(x, dtype=np.float64)
    if len(y) < n_fft:
        y = np.pad(y, (0, n_fft - len(y)))
    win = np.hanning(n_fft)
    n_frames = 1 + (len(y) - n_fft) // hop
    if n_frames < 2:
        return np.zeros((0, N_MELS), dtype=np.float32)
    idx = np.arange(n_fft)[None, :] + hop * np.arange(n_frames)[:, None]
    frames = y[idx] * win
    power = np.abs(np.fft.rfft(frames, axis=1)) ** 2
    mel = power @ fb.T
    logmel = np.log(mel + 1e-10)
    logmel -= logmel.mean(axis=1, keepdims=True)
    return logmel.astype(np.float32)


def voiced_mask(x: np.ndarray, sr: int = SR, hop: int = 240, n_fft: int = 1024) -> np.ndarray:
    """Cheap energy gate: frames well above the utterance's noise floor."""
    y = np.asarray(x, dtype=np.float64)
    if len(y) < n_fft:
        y = np.pad(y, (0, n_fft - len(y)))
    n_frames = 1 + (len(y) - n_fft) // hop
    if n_frames < 2:
        return np.zeros(0, dtype=bool)
    idx = np.arange(n_fft)[None, :] + hop * np.arange(n_frames)[:, None]
    energy = np.mean(y[idx] ** 2, axis=1)
    db = 10.0 * np.log10(energy + 1e-12)
    thr = np.percentile(db, 95) - 32.0
    return db >= max(thr, np.percentile(db, 5))


def shape_distance(a: np.ndarray, b: np.ndarray) -> float:
    """DTW-aligned RMS difference of the two log-mel (shape-only) sequences.

    DTW absorbs time-warp differences, so speaking rate cannot pass for identity.
    """
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    d = _dtw_cost(a, b)
    return float(np.sqrt(d))


def _dtw_cost(a: np.ndarray, b: np.ndarray, band: int = 64) -> float:
    """Sakoe-Chiba banded DTW, variance-normalised so the number is an RMS in dB/ln.

    Returns the mean squared cost along the optimal path.
    """
    n, m = len(a), len(b)
    band = max(band, abs(n - m) + 2)
    big = np.inf
    cost = np.full((n + 1, m + 1), big, dtype=np.float64)
    cost[0, 0] = 0.0
    frame_cost = np.full((n, m), big, dtype=np.float64)
    for i in range(n):
        lo = max(0, i - band)
        hi = min(m, i + band + 1)
        diff = a[i][None, :] - b[lo:hi]
        frame_cost[i, lo:hi] = np.mean(diff * diff, axis=1)
    for i in range(1, n + 1):
        lo = max(1, i - band)
        hi = min(m, i + band)
        for j in range(lo, hi + 1):
            best = min(cost[i - 1, j - 1], cost[i - 1, j], cost[i, j - 1])
            cost[i, j] = frame_cost[i - 1, j - 1] + best
    return float(cost[n, m] / (n + m))


def speaker_distance(render: np.ndarray, reference: np.ndarray) -> float:
    """Shape distance between a render and a real recording of the same words."""
    ra, rb = active_region(render), active_region(reference)
    ma = mel_logspec(ra)[voiced_mask(ra)]
    mb = mel_logspec(rb)[voiced_mask(rb)]
    return shape_distance(ma, mb)
