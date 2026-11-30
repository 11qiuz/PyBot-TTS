"""Text-only spectral calibration for the native Mandarin speaker.

The fit learns broad filter gains between baseline and aligned natural training
waveforms. Application needs only the baseline waveform and a cached profile.
"""

from __future__ import annotations

import argparse
import hashlib
import json

import numpy as np
from scipy.fft import dct
from scipy.ndimage import gaussian_filter1d
from scipy.cluster.vq import kmeans2
from scipy.spatial.distance import cdist

from exp_20_pybot_larynx import EXP_DIR, SR
from exp_20_pybot_larynx.acoustics.knowledge import get_splits, load_v15_index_cached
from exp_20_pybot_larynx.clone.verify_clone_melcd import _active_slice, _rms_norm
from exp_v15_bznsyp_tts.eval_v15 import _dtw_align_path
from exp_v15_bznsyp_tts.index_bznsyp_v15 import read_bznsyp_wav_24k
from exp_v5_eval.metrics import _mel_filterbank, compute_spectral_distances
from pybot_webui import engine

OUT = EXP_DIR / "samples" / "zh_native_spectral_calibration"
HOP, WIN, NFFT = 240, 600, 2048
WINDOW = np.hamming(WIN)
FB = _mel_filterbank(SR, NFFT, 40)
CENTERS = FB.argmax(axis=1)
# Linear interpolation on log frequency between adjacent mel centers.
LOG_BIN = np.log1p(np.arange(NFFT // 2 + 1) * SR / NFFT / 700)
INTERP = np.column_stack(
    [np.interp(LOG_BIN, LOG_BIN[CENTERS], row) for row in np.eye(len(CENTERS))]
)
CASES = {
    "static": ("static", 1.0),
    "linear": ("linear", 1.0),
    "local": ("local", 1.0),
    "local_half": ("local", 0.55),
    "local_high": ("local", 1.4),
}


def analyze(wav):
    padded = np.pad(wav, (WIN // 2, WIN // 2 + HOP))
    frames = np.lib.stride_tricks.sliding_window_view(padded, WIN)[::HOP]
    rms = np.sqrt(np.mean(frames**2, axis=1) + 1e-18)
    spectrum = np.fft.rfft(
        (frames - frames.mean(axis=1, keepdims=True)) * WINDOW, n=NFFT
    )
    power = np.abs(spectrum) ** 2
    shape = 10 * np.log10(np.maximum(power @ FB.T, 1e-12))
    shape -= shape.mean(axis=1, keepdims=True)
    cq = dct(shape, axis=1, norm="ortho")[:, 1:19]
    idx = np.arange(len(frames))
    past = cq[np.maximum(0, idx - 3), :8]
    future = cq[np.minimum(idx + 3, len(cq) - 1), :8]
    ac = np.fft.irfft(power, n=NFFT)[:, 48:310]
    lag = np.argmax(ac, axis=1)
    periodicity = ac[idx, lag] / np.maximum(
        np.sum((frames * WINDOW) ** 2, axis=1), 1e-10
    )
    energy = np.maximum(
        -55, 20 * np.log10(np.maximum(rms, 1.0e-9) / max(rms.max(), 1.0e-9))
    )
    feats = np.column_stack(
        [cq, past, future, periodicity, np.log2(SR / (lag + 48)), energy]
    )
    return shape, feats, rms, frames


def design(x, centers, mode):
    base = np.column_stack([np.ones(len(x)), x])
    if mode == "static":
        return base[:, :1]
    if mode == "linear":
        return base
    d = cdist(x[:, :18], centers, "sqeuclidean")
    kernels = np.exp(-np.minimum(35.0, d / (2 * 8.0)))
    return np.column_stack([base, kernels])


def fit(examples):
    all_x, all_y = [], []
    for synthetic, real in examples:
        bs, bx, br, _ = analyze(synthetic)
        rs, _, rr, _ = analyze(real)
        active = br >= 0.1 * br.max()
        real_active = rr >= 0.1 * rr.max()
        i, j = _dtw_align_path(bs[active], rs[real_active])
        all_x.append(bx[active][i])
        all_y.append(rs[real_active][j] - bs[active][i])
    x, y = np.concatenate(all_x), np.concatenate(all_y)
    mean, std = x.mean(axis=0), np.maximum(x.std(axis=0), 0.05)
    x = np.clip((x - mean) / std, -4, 4)
    rng = np.random.default_rng(20261129)
    anchors, _ = kmeans2(
        x[rng.choice(len(x), min(len(x), 6000), replace=False), :18],
        64,
        iter=15,
        minit="++",
        seed=714,
    )
    params = dict(mean=mean, std=std, centers=anchors)
    for mode in ("static", "linear", "local"):
        mat = design(x, anchors, mode)
        reg = np.eye(mat.shape[1]) * (len(x) * 0.002)
        reg[0, 0] = 1.0e-8
        params[mode] = np.linalg.solve(mat.T @ mat + reg, mat.T @ np.clip(y, -24, 24))
    return params


def apply_calibration(wav, params, mode="local", strength=1.0):
    """Apply the training-only spectral EQ to a mono 24 kHz synthesis."""
    _, feats, rms, frames = analyze(wav)
    x = np.clip((feats - params["mean"]) / params["std"], -4, 4)
    delta = design(x, params["centers"], mode) @ params[mode]
    gains = np.clip(gaussian_filter1d(delta, sigma=0.65, axis=0) * strength, -14, 14)
    gains *= np.clip(
        (20 * np.log10((rms + 1e-12) / (rms.max() + 1e-12)) + 45) / 15, 0, 1
    )[:, None]
    filt = 10 ** ((gains @ INTERP.T) / 20)
    # Filter the original, non-centered spectrum and restore each frame's RMS.
    spec = np.fft.rfft(frames * WINDOW, n=NFFT)
    y = np.fft.irfft(spec * filt, n=NFFT)[:, :WIN]
    norm = np.sqrt(
        np.sum((frames * WINDOW) ** 2, axis=1) / (np.sum(y**2, axis=1) + 1.0e-18)
    )
    y *= np.clip(norm, 0.25, 4)[:, None] * WINDOW
    length = (len(frames) - 1) * HOP + WIN
    summed, weights = np.zeros(length), np.zeros(length)
    for start, frame in zip(range(0, length - WIN + 1, HOP), y):
        summed[start : start + WIN] += frame
        weights[start : start + WIN] += WINDOW**2
    out = summed / np.maximum(weights, 1e-12)
    result = out[WIN // 2 : WIN // 2 + len(wav)]
    assert len(result) == len(wav) and np.isfinite(result).all()
    return result


def samples(studio, ids, metas, cache, tag):
    for n, uid in enumerate(ids):
        meta = metas[uid]
        key = cache / f"{uid}.npz"
        if key.exists():
            with np.load(key) as f:
                yield uid, f["dry"], f["ref"]
            continue
        clip = studio.synthesize_segment(meta["text"], clip_id=uid)
        assert clip.n_zh and not clip.n_en and not clip.params["clone_profile_id"]
        dry = clip.samples
        raw = read_bznsyp_wav_24k(EXP_DIR.parent / "legacy" / meta["wav_path"])
        ref = _rms_norm(_active_slice(raw, None, None), target_dbfs=-20)
        np.savez(key, dry=dry, ref=ref)
        if (n + 1) % 20 == 0:
            print(tag, n + 1, "/", len(ids), flush=True)
        yield uid, dry, ref


def score(wav, ref):
    wav = _rms_norm(_active_slice(wav, None, None), target_dbfs=-20)
    return compute_spectral_distances(ref, wav, sr=SR)["mel_lsd_db"]


def evaluate(pairs, params, cases):
    rows = []
    for uid, dry, ref in pairs:
        row = {"uid": uid, "baseline": score(dry, ref)}
        for label in cases:
            kind, strength = CASES[label]
            wav = apply_calibration(dry, params, kind, strength)
            row[label] = score(wav, ref)
        rows.append(row)
    return rows


def run(train_count, dev_count):
    OUT.mkdir(parents=True, exist_ok=True)
    cache = OUT / "pairs"
    cache.mkdir(exist_ok=True)
    train, dev, test = get_splits()
    train = sorted(
        train, key=lambda u: hashlib.sha256(("spec-eq-" + u).encode()).digest()
    )[:train_count]
    dev = sorted(dev, key=lambda u: hashlib.sha256(("spec-eq-" + u).encode()).digest())[
        :dev_count
    ]
    assert not (set(train) & set(dev) or set(test) & (set(train) | set(dev)))
    idx = load_v15_index_cached()
    train_meta = idx["train_utt_metas"]
    test_meta = idx["held_utt_metas"]
    assert (
        len(
            {train_meta[u]["text"] for u in train}
            & {test_meta[u]["text"] for u in test}
        )
        == 0
    )
    studio = engine.LarynxStudioEngine()
    studio.ensure_ready()
    params = fit(
        (dry, ref) for _, dry, ref in samples(studio, train, train_meta, cache, "train")
    )
    np.savez(OUT / "profile.npz", **params)
    dev_rows = evaluate(samples(studio, dev, train_meta, cache, "dev"), params, CASES)

    def avg(rows, k):
        return float(np.mean([r[k] for r in rows]))

    dev_mean = {label: avg(dev_rows, label) for label in ["baseline", *CASES]}
    selected = min(CASES, key=dev_mean.get)
    protocol = dict(
        train=train,
        dev_mean=dev_mean,
        dev_rows=dev_rows,
        selected=selected,
        selected_mode=CASES[selected],
        profile_sha256=hashlib.sha256((OUT / "profile.npz").read_bytes()).hexdigest(),
    )
    (OUT / "dev_lock.json").write_text(json.dumps(protocol, indent=2), encoding="utf8")
    print("dev", dev_mean, "selected", selected, flush=True)
    test_rows = evaluate(
        samples(studio, test, test_meta, cache, "held"), params, [selected]
    )
    report = dict(
        **protocol,
        held_rows=test_rows,
        held_mean={k: avg(test_rows, k) for k in ("baseline", selected)},
        improved=sum(r[selected] < r["baseline"] for r in test_rows),
    )
    (OUT / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print("held", report["held_mean"], report["improved"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-count", type=int, default=120)
    parser.add_argument("--dev-count", type=int, default=16)
    a = parser.parse_args()
    run(a.train_count, a.dev_count)
