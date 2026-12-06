"""Predict five-phase vowel envelopes, with or without alignment of two spectral peaks."""

from collections import Counter
from dataclasses import dataclass, replace
import pickle

import numpy as np
from scipy.linalg import solve
from scipy.ndimage import gaussian_filter1d

from exp_20_pybot_larynx import N_BINS, N_CEP, SR
from exp_20_pybot_larynx.clone.probe_english_envelope import log_level
from exp_20_pybot_larynx.larynx.synth import cep_to_log_env, log_env_to_cep

from .m15_lj_data import DB_PER_NEPER, N_KNOTS, TOKENS, vowel_contexts
from .m15_lj_model import design


FREQ = np.linspace(0., SR / 2, N_BINS)
FREQ_STEP = FREQ[1]
LOW = np.flatnonzero((FREQ >= 210.) & (FREQ <= 1110.))
MID = np.flatnonzero((FREQ >= 690.) & (FREQ <= 3600.))
ANCHOR_HZ = 4800.
MIN_GAP = 260.
MAX_DELTA_DB = 12.
ARMS = ("mean", "direct", "aligned")


def contexts(phones):
    vowels, phrases = vowel_contexts(phones)
    for v in vowels:
        i = v.phone
        symbol = phones[i]["arpabet"].rstrip("012")
        left = phones[i-1]["ipa"] if i and phrases[i-1] == v.phrase else "sil"
        right = phones[i+1]["ipa"] if i+1 < len(phones) and phrases[i+1] == v.phrase else "sil"
        keys = (f"left={left}", f"right={right}", f"vowel/left={symbol}/{left}",
                f"vowel/right={symbol}/{right}", f"vowel/sequence={left}/{symbol}/{right}")
        yield symbol, replace(v, features=v.features + keys)


def prominence(env):
    smoothed = gaussian_filter1d(env, 1.25, axis=-1, mode="nearest")
    return smoothed - gaussian_filter1d(smoothed, 6.0, axis=-1, mode="nearest")


def spectral_peaks(env, prior=None):
    height = prominence(env)
    low_score, mid_score = height[..., LOW], height[..., MID]
    if prior is not None:
        low_score = low_score - .65 * (np.log(FREQ[LOW] / prior[..., :1]) / .26) ** 2
        mid_score = mid_score - .65 * (np.log(FREQ[MID] / prior[..., 1:2]) / .23) ** 2
    first = FREQ[LOW[np.argmax(low_score, axis=-1)]]
    mid_score = np.where(FREQ[MID] >= first[..., None] + MIN_GAP, mid_score, -np.inf)
    second = FREQ[MID[np.argmax(mid_score, axis=-1)]]
    return np.stack((first, second), axis=-1)


def warp_spectrum(env, source_peaks, destination_peaks):
    """Move the two peaks by a monotone piecewise-linear frequency map."""
    s1, s2 = np.moveaxis(source_peaks, -1, 0)[..., None]
    d1, d2 = np.moveaxis(destination_peaks, -1, 0)[..., None]
    pos = np.where(FREQ <= d1, FREQ * s1 / d1,
                   np.where(FREQ <= d2, s1 + (FREQ - d1) * (s2 - s1) / (d2 - d1),
                            np.where(FREQ < ANCHOR_HZ, s2 + (FREQ - d2) * (ANCHOR_HZ - s2) / (ANCHOR_HZ - d2), FREQ)))
    pos = np.clip(pos / FREQ_STEP, 0, N_BINS - 1)
    lo, hi = pos.astype(int), np.ceil(pos).astype(int)
    w = pos - lo
    return (1. - w) * np.take_along_axis(env, lo, axis=-1) + w * np.take_along_axis(env, hi, axis=-1)


def measure_training(fit_ids):
    with TOKENS.open("rb") as handle:
        data = pickle.load(handle)
    if data["speaker"] != "ljspeech" or not set(fit_ids) <= set(data["train_ids"]):
        raise ValueError("This experiment needs the isolated LJSpeech alignments")
    keep = set(fit_ids)
    records, symbols, vowels, used = [], [], [], []
    for u in data["utterances"]:
        if u["id"] not in keep:
            continue
        phones = u["phones"]
        before = len(records)
        for symbol, v in contexts(phones):
            ph = phones[v.phone]
            if ph["voiced_frac"] < .70 or ph["dur_ms"] < 25.:
                continue
            cep = np.asarray(ph["cep_5"], dtype=np.float32)
            if cep.shape != (N_KNOTS, N_CEP) or not np.isfinite(cep).all():
                raise ValueError(f"Invalid token spectrum in {u['id']}")
            records.append(cep)
            symbols.append(symbol)
            vowels.append(v)
        if len(records) > before:
            used.append(u["id"])
    return np.stack(records), np.asarray(symbols), vowels, used


@dataclass
class Model:
    keys: np.ndarray
    symbols: np.ndarray
    anchors: np.ndarray
    direct_weights: np.ndarray
    normal_weights: np.ndarray
    peak_weights: np.ndarray

    @classmethod
    def fit(cls, cep, symbols, vowels):
        phone_names, ids = np.unique(symbols, return_inverse=True)
        mean_center = np.stack([cep[ids == j, 2].mean(axis=0) for j in range(len(phone_names))])
        anchors = spectral_peaks(cep_to_log_env(mean_center))
        normal = np.empty_like(cep)
        positions = np.empty((*cep.shape[:2], 2), dtype=np.float32)
        for start in range(0, len(cep), 512):
            take = slice(start, start + 512)
            env = cep_to_log_env(cep[take])
            canonical = np.broadcast_to(anchors[ids[take], None, :], (*env.shape[:2], 2))
            peak = spectral_peaks(env, canonical)
            normal[take] = log_env_to_cep(warp_spectrum(env, peak, canonical))
            positions[take] = np.log(peak)

        counts = Counter(key for v in vowels for key in v.features)
        keys = np.asarray(sorted(key for key, count in counts.items() if count >= 20))
        x = design(vowels, keys)
        gram = (x.T @ x).toarray()
        penalty = np.full(len(keys), 30.)
        penalty[np.flatnonzero(keys == "intercept")] = .01
        gram.flat[::len(gram)+1] += penalty
        y = np.column_stack((cep[:, :, 1:].reshape(len(cep), -1), normal[:, :, 1:].reshape(len(cep), -1),
                             positions.reshape(len(cep), -1)))
        weights = solve(gram, x.T @ y, assume_a="pos").astype(np.float32)
        n = N_KNOTS * (N_CEP - 1)
        return cls(keys, phone_names, anchors, weights[:, :n], weights[:, n:2*n], weights[:, 2*n:])

    def predict(self, entries):
        names, vowels = zip(*entries)
        x = design(vowels, self.keys)
        direct = spectrum_coefficients(x @ self.direct_weights)
        normal = spectrum_coefficients(x @ self.normal_weights)
        peak = np.exp((x @ self.peak_weights).reshape(len(names), N_KNOTS, 2))
        first = np.clip(peak[..., 0], FREQ[LOW[0]], FREQ[LOW[-1]])
        second = np.clip(peak[..., 1], np.maximum(first + MIN_GAP, FREQ[MID[0]]), FREQ[MID[-1]])
        positions = np.stack((first, second), axis=-1)
        index = {name: i for i, name in enumerate(self.symbols)}
        default = np.median(self.anchors, axis=0)
        anchors = np.stack([self.anchors[index[n]] if n in index else default for n in names])
        canonical = np.broadcast_to(anchors[:, None, :], positions.shape)
        aligned = log_env_to_cep(warp_spectrum(cep_to_log_env(normal), canonical, positions))
        aligned[..., 0] = 0.
        return direct, aligned

    def save(self, path):
        with path.with_suffix(".tmp").open("wb") as handle:
            np.savez_compressed(handle, **vars(self))
        path.with_suffix(".tmp").replace(path)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as saved:
            return cls(**{name: saved[name] for name in saved.files})


def spectrum_coefficients(flat):
    parts = flat.reshape(-1, N_KNOTS, N_CEP - 1)
    return np.concatenate((np.zeros((*parts.shape[:2], 1)), parts), axis=-1)


def interpolate_knots(knots, length):
    index = np.clip((np.arange(length) + .5) * len(knots) / length - .5, 0, len(knots) - 1)
    lo, hi = index.astype(int), np.ceil(index).astype(int)
    w = (index - lo)[:, None]
    return knots[lo] * (1. - w) + knots[hi] * w


def edge_window(length):
    index = np.arange(length)
    return np.minimum(1., np.minimum(index, index[::-1]) / 2.)


def set_shape(receiver, donor, taper):
    result = receiver + (donor - receiver) * taper[:, None]
    result += log_level(receiver) - log_level(result)
    return result


def apply(control, spans, entries, predicted, *, strength, center_only=False,
          band=slice(1, N_CEP), preserve_center=False):
    out = control.copy()
    for (_, v), knots in zip(entries, predicted):
        a, b = spans[v.phone]
        n = b - a
        if n < 4:
            continue
        base = control.log_env[a:b]
        before = log_env_to_cep(base)
        after = interpolate_knots(knots, n)
        delta = after - before
        delta[:, :band.start] = 0.
        delta[:, band.stop:] = 0.
        if center_only:
            delta[:] = delta[control.voiced[a:b]].mean(axis=0) if control.voiced[a:b].any() else 0.
        taper = edge_window(n) * control.voiced[a:b]
        if preserve_center and np.any(taper):
            delta -= np.average(delta, axis=0, weights=taper)
        change = cep_to_log_env(delta)
        maximum = MAX_DELTA_DB / DB_PER_NEPER
        if preserve_center:
            # One scaling factor keeps the average of the windowed shape correction at zero.
            change *= strength * min(1., maximum / max(1e-9, float(np.max(np.abs(change)))))
        else:
            change *= strength * np.minimum(1., maximum / np.maximum(1e-9, np.max(np.abs(change), axis=1)))[:, None]
        out.log_env[a:b] = set_shape(base, base + change, taper)
    return out


def predict_controls(model, phones, spans, control, strength):
    entries = list(contexts(phones))
    result = {"baseline": control}
    if not entries:
        result.update({arm: control.copy() for arm in ARMS})
        return result
    direct, aligned = model.predict(entries)
    result["mean"] = apply(control, spans, entries, direct, strength=strength, center_only=True)
    result["direct"] = apply(control, spans, entries, direct, strength=strength)
    result["aligned"] = apply(control, spans, entries, aligned, strength=strength)
    return result
