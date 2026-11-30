"""Audit the exact last listening page and existing frozen English verification WAVs."""
from __future__ import annotations

import base64
import hashlib
import io
import json
import re
from fractions import Fraction

import numpy as np
from scipy import ndimage, signal
from scipy.io import wavfile

from exp_20_pybot_larynx import SR, HOP
from exp_20_pybot_larynx.clone import build_base_timbre_listen as page
from exp_20_pybot_larynx.samples.english_buzz_20261127.measure import measures
from exp_v6_vocoder.vocoder import _extract_f0_padded

OUT = page.SAMPLES / "buzz_baseline_audit"
FRESH = page.SAMPLES / "arctic_fresh_texts"
SPEECH = page.SAMPLES / "bdl_rms_bilingual"
ZH = page.ZH
MOD_HOP = 60
METRICS = ("rho_high", "flutter_db")


def read_json(path):
    return json.loads(path.read_text("utf8"))


def pcm(source):
    rate, samples = wavfile.read(source)
    assert samples.dtype == np.int16 and samples.ndim == 1
    y = samples.astype(float) / 32768
    ratio = Fraction(SR, rate)
    return signal.resample_poly(y, ratio.numerator, ratio.denominator) if rate != SR else y


def voiced_features(y):
    n = 1 + (len(y) - 1) // HOP
    f0, voiced = _extract_f0_padded(np.pad(y, 480), n, 480, sr=SR, hop=HOP, win_len=960)
    return f0, voiced


def modulation(y):
    windows = np.lib.stride_tricks.sliding_window_view(np.pad(y, 300), 600)[::MOD_HOP]
    spectra = np.abs(np.fft.rfft(windows * np.hanning(600), 1024)) ** 2
    freqs = np.fft.rfftfreq(1024, 1 / SR)
    edges = np.geomspace(700 + 200, 700 + 6000, 13) - 700
    powers = np.stack([spectra[:, (freqs >= lo) & (freqs < hi)].sum(axis=1)
                       for lo, hi in zip(edges[:-1], edges[1:])], axis=1)
    level = powers.sum(axis=1)
    db = 10 * np.log10(np.maximum(powers, powers.max() * 1e-6))
    shape = db - db.mean(axis=1, keepdims=True)
    sos = signal.butter(3, (20, 80), btype="bandpass", fs=SR / MOD_HOP, output="sos")
    mod = np.sqrt(np.mean(signal.sosfiltfilt(sos, shape, axis=0) ** 2, axis=1))
    f0, voiced = voiced_features(y)
    valid = ndimage.minimum_filter1d(voiced.astype(int), 11, mode="constant") > 0
    valid &= (ndimage.maximum_filter1d(f0, 11) < 1.12 * ndimage.minimum_filter1d(f0, 11))
    nearest = np.minimum((np.arange(len(mod)) + 1) // 2, len(valid) - 1)
    return mod, valid[nearest] & (level > level.max() * 1e-3)


def align_trimmed(y, other):
    # The two Mandarin clips were cropped independently after waveform generation.
    # Use envelope correlation only to register their activity clocks.
    def envelope(w):
        windows = np.lib.stride_tricks.sliding_window_view(np.pad(w, 120), 240)[::MOD_HOP]
        power = np.abs(np.fft.rfft(windows * np.hanning(240))) ** 2
        bands = [power[:, i:j].sum(axis=1) for i, j in ((2, 7), (7, 16), (16, 32), (32, 65))]
        db = np.log(np.maximum(bands, np.max(bands) * 1e-6))
        return (db - db.mean(axis=1, keepdims=True)) / db.std(axis=1, keepdims=True)
    a, b = envelope(y), envelope(other)
    def corr(d):
        i, j = max(0, -d), max(0, d)
        n = min(a.shape[1]-i, b.shape[1]-j)
        return np.mean([np.corrcoef(x, y)[0, 1] for x, y in zip(a[:, i:i+n], b[:, j:j+n])])
    scores = {d: corr(d) for d in range(-20, 21)}
    offset = max(scores, key=scores.get)
    return offset, scores[offset]


def audit_waveforms(waves):
    vectors = {name: modulation(y) for name, y in waves.items()}
    studio, corrected = waves["studio"], waves["corrected"]
    offset, correlation = (0, None) if len(studio) == len(corrected) else align_trimmed(studio, corrected)
    old_start, new_start = max(0, -offset), max(0, offset)
    old_mask, new_mask = vectors["studio"][1], vectors["corrected"][1]
    count = min(len(old_mask) - old_start, len(new_mask) - new_start)
    old_range, new_range = slice(old_start, old_start + count), slice(new_start, new_start + count)
    common = old_mask[old_range] & new_mask[new_range]
    result = {}
    for name, y in waves.items():
        hist = measures(y)
        mod, mask = vectors[name]
        if name in ("studio", "corrected"):
            mod = mod[old_range if name == "studio" else new_range]
            mask = common
        if not mask.any():
            raise ValueError("No stable voiced interior")
        result[name] = dict(rho_high=hist["rho_high"], rho_frames=hist["nv"],
                            flutter_db=float(np.median(mod[mask])), flutter_frames=int(mask.sum()))
    result["registration"] = dict(corrected_offset_ms=offset * MOD_HOP / SR * 1000,
                                  envelope_correlation=correlation)
    return result


def heard_inputs():
    blocks = re.findall(r'<section\b[^>]*>(.*?)</section>', page.PAGE.read_text("utf8"), re.S)
    assert len(blocks) == 6
    zh = read_json(ZH / "manifest.json")
    trials = []
    for row, anchor in zip(zh, reversed(zh)):
        uid = row["uid"]
        trials.append(("bznsyp", uid, ZH / anchor["files"]["recording"], ZH / row["files"]["recording"],
                       ZH / row["files"]["baseline"], ZH / row["files"]["source_eq"],
                       page.SAMPLES / "zh_buzz_followup" / f"{uid}_c0.wav"))
    prior = read_json(page.SAMPLES / "bdl_rms_route_audit/listening_01/key.json")
    for row in prior["trials"]:
        sp, sid = row["speaker"], row["sentence"]
        real = SPEECH / "wav" / sp
        trials.append((sp, sid, real / f"{sp}_{prior['anchor']}.wav", real / f"{sp}_{sid}.wav",
                       page.EN_BASELINE / f"{sp}_{sid}_studio.wav",
                       page.EN_CANDIDATE / f"{sp}_{sid}_output_energy_shape.wav",
                       SPEECH / "renders/c0/n200" / f"{sp}_{sid}.wav"))
    for number, (block, paths) in enumerate(zip(blocks, trials, strict=True), 1):
        sp, sid, anchor, same, baseline, new, c0 = paths
        embedded = re.findall(r'<audio[^>]+src="([^"]+)"', block)
        expected = page.matched_urls((anchor, baseline, new))
        assert len(embedded) == 3 and embedded[0] == expected[0] and set(embedded[1:]) == set(expected[1:])
        blobs = [base64.b64decode(url.split(",")[1]) for url in embedded]
        corrected_index = embedded.index(expected[2])
        waves = dict(real=pcm(same), c0=pcm(c0), studio=pcm(io.BytesIO(blobs[3 - corrected_index])),
                     corrected=pcm(io.BytesIO(blobs[corrected_index])))
        yield dict(sp=sp, sid=sid, trial=number, corrected_side="AB"[corrected_index-1],
                   embedded_sha256=[hashlib.sha256(b).hexdigest() for b in blobs],
                   paths=[str(path.relative_to(page.REPO)) for path in paths[2:]]), waves


def fresh_inputs():
    records = read_json(FRESH / "frozen_texts.json")["rows"]
    for row in records:
        sid = row["sentence"]
        for sp in ("bdl", "rms"):
            prefix = f"{sp}_{sid}"
            yield dict(sp=sp, sid=sid), dict(real=pcm(FRESH / "recordings" / f"{prefix}.wav"),
                  studio=pcm(FRESH / "published" / f"{prefix}_studio.wav"),
                  corrected=pcm(FRESH / "published" / f"{prefix}_published.wav"))


def summarize(rows, bootstrap=False):
    out = {}
    ids = sorted({r["sid"] for r in rows})
    for key in METRICS:
        data = np.array([[r["scores"][s][key] for s in ("real", "studio", "corrected")] for r in rows])
        real, old, new = data.T
        change = new - old
        delta_error = abs(new - real) - abs(old - real)
        stats = dict(real=real.mean(), studio=old.mean(), corrected=new.mean(),
                     shift=change.mean(), increased=int(sum(change > 0)),
                     delta_abs_error=delta_error.mean(), farther=int(sum(delta_error > 0)), n=len(rows))
        if bootstrap:
            clusters = np.array([[v[[r["sid"] == sid for r in rows]].mean() for v in (change, delta_error)]
                                 for sid in ids])
            picks = np.random.default_rng(20261129).integers(len(ids), size=(10000, len(ids)))
            ci = np.quantile(clusters[picks].mean(axis=1), [.025, .975], axis=0).T
            stats.update(shift_ci=ci[0].tolist(), delta_abs_error_ci=ci[1].tolist())
        out[key] = stats
    return out


def main():
    results = {}
    for name, source in (("heard", heard_inputs()), ("fresh", fresh_inputs())):
        rows = []
        for meta, waves in source:
            rows.append(dict(**meta, scores=audit_waveforms(waves)))
        groups = {"all": rows, **{sp: [r for r in rows if r["sp"] == sp] for sp in {r["sp"] for r in rows}}}
        results[name] = dict(rows=rows, groups={k: summarize(v, bootstrap=name == "fresh") for k, v in groups.items()})
        (OUT / "results.json").write_text(json.dumps(results, indent=2, allow_nan=False), "utf8")
        print(name, results[name]["groups"]["all"], flush=True)


if __name__ == "__main__":
    main()
