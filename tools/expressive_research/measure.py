"""DSP diagnostics. No inferred opinion score or learned recognizer."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.fft import rfft, irfft
from scipy.io import wavfile
from scipy.ndimage import minimum_filter1d
from scipy.signal import butter, sosfilt

from exp_20_pybot_larynx import SR, HOP
from . import OUT


def output_path(path: Path) -> Path:
    out = path.resolve()
    if not out.is_relative_to(OUT.resolve()) or out == OUT.resolve():
        raise ValueError(path)
    out.parent.mkdir(exist_ok=True, parents=True)
    return out


def write_report(name, data):
    def convert(x):
        if isinstance(x, np.generic):
            return x.item()
        if isinstance(x, np.ndarray):
            return x.tolist()
        raise TypeError(type(x).__name__)
    output_path(OUT / name).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False,
                                        default=convert) + "\n", encoding="utf-8")


def db(x):
    return 20 * np.log10(np.maximum(x, 1e-9))


def rms(y, axis=None):
    return np.sqrt(np.mean(y*y, axis=axis))


def write_wave(path: Path, y: np.ndarray, gain=1.0):
    path = output_path(path)
    if not len(y) or not np.all(np.isfinite(y)):
        raise ValueError("Invalid signal")
    if np.max(np.abs(y)) * gain > 1.0:
        raise ValueError("Clipping in " + path.name)
    wavfile.write(path, SR, np.rint(y * (32767.0 * gain)).astype("<i2"))


def frames(y, win=720, hop=HOP):
    x = np.pad(y, (win//2, win//2 - 1))
    return np.lib.stride_tricks.sliding_window_view(x, win)[::hop]


def period_track(y, *, lo=85, hi=490):
    """Unbiased normalized correlation on a 35 ms moving window.

    Independent of the intended F0. A short-lag prior breaks octave ties.
    Returns frequency candidates, periodicity and lag (also in unvoiced regions).
    """
    x = sosfilt(butter(3, (75, 2300), fs=SR, btype="bandpass", output="sos"), y)
    w = frames(x, 840)
    w = w - w.mean(axis=1, keepdims=True)
    lag = np.arange(int(SR / hi), min(round(SR / lo), w.shape[1]//2) + 1)
    r = irfft(np.square(np.abs(rfft(w, n=2048, axis=1))), axis=1)[:, lag]
    s = np.cumsum(w*w, axis=1)
    rr = r / np.sqrt(np.maximum(1e-20, s[:, -lag-1] * (s[:, -1:] - s[:, lag-1])))
    peaks = (rr[:, 1:-1] > rr[:, :-2]) & (rr[:, 1:-1] >= rr[:, 2:])
    score = rr[:, 1:-1] - 0.085*np.log2(lag[1:-1] / lag[0])
    idx = np.argmax(np.where(peaks, score, -3.), axis=1) + 1
    a, b, c = (rr[np.arange(len(rr)), idx+i] for i in (-1, 0, 1))
    d = np.clip(.5*(c-a) / np.maximum(2*b-a-c, 1e-9), -.5, .5)
    return SR / (lag[idx] + d), np.where(peaks.any(axis=1), b, 0.), lag[idx]


def summary(y, ctrl, mask=None):
    """Measure wave output on a stable speech mask and report controls separately."""
    if not np.isfinite(y).all() or len(y) == 0:
        raise ValueError("Invalid render")
    v = ctrl.voiced
    y = y[:len(v)*HOP]
    p, ac, lags = period_track(y)
    lvl = db(rms(frames(y, 480), axis=1))
    med_v = v if mask is None else np.asarray(mask, bool)
    cores = minimum_filter1d(med_v.astype(int), 7, mode="constant") > 0
    if cores.sum() < 3:
        cores = med_v.copy()
    if not cores.any():
        cores = lvl > lvl.max()-20.
    voiced = v & cores & (ctrl.f0_hz > 50)
    spec = np.abs(rfft(frames(y)[cores] * np.hanning(720), n=1024, axis=-1))**2
    f = np.arange(513) * SR / 1024
    def level(a,b):
        return 10*np.log10(np.maximum(spec[:, (f>=a)&(f<b)].sum(axis=1), 1e-20))
    def median(x):
        return round(float(np.median(x)), 4) if len(x) else None
    def hi_ac():
        hi = sosfilt(butter(4, (3500, 7000), fs=SR, btype="bandpass", output="sos"), y)
        a = frames(hi, 840)[cores]
        top = a[:, :480]
        b = np.take_along_axis(a, lags[cores,None] + np.arange(480), axis=1)
        c = np.mean(top*b, axis=1) / np.maximum(1e-15, rms(top,1)*rms(b,1))
        return median(c)
    low = level(120,1600)
    core_pitch = p[cores & (ac>.55)]
    # Do not describe a few accidental autocorrelation peaks in noise as a
    # speaker's register. Still expose the mask coverage for comparisons.
    reliable = len(core_pitch)>=max(4,.25*cores.sum())
    err = np.abs(12*np.log2(p[voiced]/ctrl.f0_hz[voiced]))
    return {
        "seconds":len(y)/SR, "rms_db":float(db(rms(y))), "peak":float(np.max(abs(y))),
        "voiced_control_fraction":float(v.mean()),
        "control_f0":median(ctrl.f0_hz[v]), "control_rd":median(ctrl.rd[v]),
        "control_bap":median(ctrl.bap[v]), "control_bap_low":median(ctrl.bap[v,0]),
        "control_bap_sat":float(np.mean(ctrl.bap[v] >= .9949)) if v.any() else None,
        "control_tilt":median(ctrl.glottal_tilt_db_per_oct[v]),
        "core_frames":int(cores.sum()), "core_level_db":median(lvl[cores]),
        "core_dyn_db":float(np.ptp(np.percentile(lvl[cores],[10,90]))),
        "high_db":median(level(4500,8000)-low), "presence_db":median(level(2200,4500)-low),
        "core_periodic_ratio":float(np.mean(ac[cores]>.55)),
        "core_ac":median(ac[cores]), "core_high_ac":hi_ac(),
        "wave_f0":median(core_pitch) if reliable else None, "pitch_frames":len(core_pitch), "wave_abs_pitch_error_st":median(err),
        "wave_pitch_outliers":float(np.mean(err>3)) if len(err) else None,
        "hash_f32":hashlib.sha256(y.astype("<f4").tobytes()).hexdigest(),
    }
