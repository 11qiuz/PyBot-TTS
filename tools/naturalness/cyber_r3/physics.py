"""Signal diagnostics for the R3 calibration WAVs. WORLD is an offline pitch meter only."""

from __future__ import annotations

import numpy as np
from scipy.fft import dct
from scipy.ndimage import gaussian_filter1d
from scipy.signal import butter, find_peaks, hilbert, sosfiltfilt, stft, welch
from scipy.stats import skew

from .common import SR

HOP = 120


def runs(mask, minimum):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    for a, b in zip(edges[::2], edges[1::2]):
        if b - a >= minimum:
            yield slice(a, b)


def power_db(power):
    return 10 * np.log10(np.maximum(power, 1e-12))


def ratio_db(a, b):
    return float(power_db(np.mean(a)) - power_db(np.mean(b)))


def band(x, lo, hi):
    return sosfiltfilt(butter(4, [lo, hi], "bandpass", fs=SR, output="sos"), x)


def modulation(xs, bands, size=128):
    """Aggregate only windows long enough to resolve all requested bands."""
    values = []
    for x in xs:
        f, p = welch(x - x.mean(axis=-1, keepdims=True), fs=200.0, nperseg=min(size, x.shape[-1]))
        bins = [(f >= a) & (f <= b) for a, b in bands]
        if all(b.any() for b in bins):
            values.append([p[..., b].mean() for b in bins])
    return np.mean(values, axis=0) if values else None


def burst_features(y):
    """Measure short high-band rises without relying on phone labels."""
    x = band(y, 2500, 9000)
    power = np.mean(np.lib.stride_tricks.sliding_window_view(x, 96)[::48] ** 2, axis=1)
    db = power_db(power + 1e-10)
    change = np.diff(db)
    positive = change[(db[1:] > np.percentile(db, 85) - 25) & (change > 0)]
    result = {}
    if len(positive) >= 5:
        result["StopBurst_2ms_P95_dB"], result["StopBurst_2ms_P99_dB"] = np.percentile(positive, [95, 99])
    # Match the independent phase/transient experiment (2 ms window, 1 ms hop).
    x = band(y, 2000, 9000)
    e = np.mean(np.lib.stride_tricks.sliding_window_view(x, 48)[::24] ** 2, axis=1)
    db = power_db(e)
    floor = np.percentile(db, 70) - 6.0
    t, rise, sharp = 12, [], []
    while t < len(e) - 12:
        if db[t] > floor and db[t] - db[t - 5 : t].min() > 10:
            peak = t + np.argmax(db[t : t + 9])
            before = e[peak - 12 : peak + 1]
            rel = (before - before.min()) / max(e[peak] - before.min(), 1e-12)
            t90 = np.flatnonzero(rel <= 0.9)[-1]
            t10 = np.flatnonzero(rel[: t90 + 1] <= 0.1)
            rise.append(max(0.5, t90 - (t10[-1] if len(t10) else 0)))
            sharp.append(np.diff(db[peak - 8 : peak + 1]).max())
            t = peak + 15
        else:
            t += 1
    if rise:
        result["Onset_Rise_ms"] = np.median(rise)
        result["Onset_Peak_dB"] = np.median(sharp)
    return result


def spectra(y):
    import librosa

    power = librosa.feature.melspectrogram(
        y=y, sr=SR, n_fft=1024, hop_length=HOP, n_mels=40, fmin=80.0, fmax=10000.0
    )
    mel = power_db(np.maximum(power, 1e-10))
    frame_db = mel.mean(axis=0)
    active = frame_db > np.percentile(frame_db, 92) - 28
    out = {"Pause_Ratio": 1.0 - active.mean()}
    energy = power_db(power.sum(axis=0))
    out["LowEnergy_Ratio"] = (energy < np.percentile(energy, 95) - 35.0).mean()
    vel = np.sqrt(np.mean(np.diff(mel, axis=1) ** 2, axis=0))[active[:-1] & active[1:]]
    acc = np.sqrt(np.mean(np.diff(mel, n=2, axis=1) ** 2, axis=0))[active[:-2] & active[1:-1] & active[2:]]
    if len(acc) >= 10:
        out["SpecAccel_P95"], out["SpecAccel_P99"] = np.percentile(acc, [95, 99])
        out["SpecAccel_P99_over_median"] = out["SpecAccel_P99"] / max(1e-6, np.median(acc))
        out["SpecVel_Med"] = np.median(vel)
    mfcc = dct(mel, type=2, axis=0, norm="ortho")[1:14]
    ps = modulation((mfcc[:, r] for r in runs(active, 32)), [(1, 7), (10, 25), (25.01, 60)])
    if ps is not None:
        out["Warble_10_25Hz_dB"] = ratio_db(ps[1], ps[0])
        out["Chatter_25_60Hz_dB"] = ratio_db(ps[2], ps[0])
    return active, out


def pitch_metrics(f0):
    stable = [12 * np.log2(f0[r][1:-1] / 150.0) for r in runs(f0 > 55, 14)]
    if not stable:
        return {}
    df = np.concatenate([np.diff(s) for s in stable])
    ddf = np.concatenate([np.diff(s, 2) for s in stable])
    out = {
        "F0_MicroJump_P99_st": np.percentile(np.abs(df), 99),
        "F0_Curvature_RMS": np.sqrt(np.mean(ddf**2)),
    }
    ps = modulation((s for s in stable if len(s) >= 32), [(0.5, 5), (10, 30)])
    if ps is not None:
        out["F0_Chatter_dB"] = ratio_db(ps[1], ps[0])
    return out


def phase_metrics(y, f0):
    voiced = f0 > 55.0
    out = {}
    f, _, z = stft(y, SR, nperseg=512, noverlap=512 - HOP)
    n = min(len(f0), z.shape[1])
    zz = z[(f >= 1500) & (f <= 6000), :n][:, voiced[:n]]
    if zz.shape[1] >= 8:
        # Remove the half-window linear delay before wrapping phase.
        gd = -np.angle(-zz[1:] * zz[:-1].conj()) * 1000 / (2 * np.pi * SR / 512.0)
        out["GD_IQR_1p5_6k_ms"] = np.median(np.percentile(gd, 75, axis=0) - np.percentile(gd, 25, axis=0))
        out["GD_Std_1p5_6k_ms"] = np.median(np.std(gd, axis=0))
    mask = np.repeat(voiced, HOP)[: len(y)]
    if mask.sum() > 200:
        out["WaveformSkew_0_1k"] = abs(skew(band(y, 60, 1000)[: len(mask)][mask]))
    _, _, z = stft(y, SR, nperseg=1024, noverlap=1024 - HOP)
    db = 20 * np.log10(np.abs(z) + 1e-9)
    # Vectorize the local peak and valley comparison over every other voiced frame.
    ix = np.flatnonzero(voiced[: db.shape[1]])[::2]
    pitch = f0[ix]
    k = np.arange(2, 25)[:, None]
    valid = (pitch >= 75) & (pitch <= 400) & (k * pitch >= 500) & ((k + 1) * pitch <= 2500)
    use = valid.sum(axis=0) >= 2
    if use.any():
        # High-F0 harmonics outside the mask may be above Nyquist. Avoid
        # indexing them even though the reduction below discards those cells.
        p = np.where(valid, np.rint(k * pitch * 1024 / SR), 1).astype(int)
        v = np.where(valid, np.rint((k + 0.5) * pitch * 1024 / SR), 1).astype(int)
        gap = np.maximum.reduce([db[p + d, ix] for d in (-1, 0, 1)]) - np.minimum.reduce(
            [db[v + d, ix] for d in (-1, 0, 1)]
        )
        out["InterHarm_Depth_dB"] = np.median((gap * valid).sum(axis=0)[use] / valid.sum(axis=0)[use])
    return out


def envelope_metrics(y, voiced, active):
    def envelope(lo, hi):
        return gaussian_filter1d(np.log(np.abs(hilbert(band(y, lo, hi))) + 1e-6), 0.008 * SR)[::HOP]

    low, high = envelope(300, 1500), envelope(3200, 7500)
    n = min(len(low), len(voiced), len(active))
    mask = active[:n] & voiced[:n]
    out = {}
    if mask.sum() >= 20:
        out["BandEnv_CoMod_r"] = np.corrcoef(low[:n][mask], high[:n][mask])[0, 1]
    env = gaussian_filter1d(np.abs(hilbert(band(y, 300, 3500))), 0.020 * SR)[::HOP]
    db = 20 * np.log10(env + 1e-6)
    peaks, _ = find_peaks(db, distance=18, prominence=3.0, height=np.percentile(db, 85) - 22)
    lengths = np.diff(peaks) * 0.005
    lengths = lengths[(lengths >= 0.08) & (lengths <= 0.75)]
    if len(lengths) >= 3:
        out["SyllableDur_CV"] = np.std(lengths) / np.mean(lengths)
    ps = modulation([db], [(2, 8), (12, 30)], size=256)
    if ps is not None:
        out["EnergyMod_2_8_vs_12_30_dB"] = ratio_db(*ps)
    return out


def extract_physics_metrics(path):
    import soundfile as sf
    import pyworld

    y, sr = sf.read(path, dtype="float64")
    if sr != SR or y.ndim != 1 or not np.isfinite(y).all() or np.max(np.abs(y)) < 1e-5:
        raise ValueError(f"Bad measurement input {path}")
    y = 0.1 * y / np.sqrt(np.mean(y * y) + 1e-12)
    active, measures = spectra(y)
    f0, _ = pyworld.harvest(y, sr, frame_period=5.0, f0_floor=60.0, f0_ceil=540.0)
    measures.update(pitch_metrics(f0))
    measures.update(phase_metrics(y, f0))
    measures.update(burst_features(y))
    measures.update(envelope_metrics(y, f0 > 55, active))
    # Short or unvoiced clips can have insufficient support. Never invent a fallback score.
    return {k: float(v) for k, v in measures.items()}
