"""Fit on LJ training pairs, select strengths on independent chapters 1-49 audio, then test chapter 50."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import zlib

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
from scipy.spatial.distance import cdist

from exp_20_pybot_larynx import EXP_DIR, HOP, REPO_ROOT, SR
from exp_20_pybot_larynx.clone.lj_spectral_calibration import (
    Calibration, FILTERS, MEL_BANDS, NFFT, native_input, predictors,
)
from exp_20_pybot_larynx.clone.probe_native_lj_base_floor import MANIFEST, SEED
from exp_20_pybot_larynx.clone.verify_clone_melcd import _active_slice, _rms_norm
from exp_20_pybot_larynx.larynx.synth_v2 import synthesize_larynx_v2
from exp_v5_eval.metrics import _dtw_mean_l2, _extract_mfcc_and_logmel


OUT = EXP_DIR / "samples" / "lj_spectral_calibration"
RAW = EXP_DIR / "crossling_data" / "ljspeech_raw" / "LJSpeech-1.1"
CONFIGS = {"base": (0., 0.), "partial": (.65, 0.), "full": (1., 0.), "full_level": (1., .7),
           "strong_level": (1.35, .9)}


def dataset():
    manifest = json.loads(MANIFEST.read_text("utf8"))
    items = {v["id"]: v for v in manifest["utterances"]}
    train = list(manifest["train_ids"])
    test = sorted(manifest["heldout_ids"])
    assert set(train).isdisjoint(test)
    occupied = {r["text"].strip().casefold() for r in items.values()}
    dev = []
    for line in (RAW / "metadata.csv").read_text("utf8").splitlines():
        uid, raw, normal = line.split("|")
        normal = (normal or raw).strip()
        if uid in items or uid.startswith("LJ050-") or not 7 <= len(normal.split()) <= 18:
            continue
        if normal.casefold() in occupied or not normal.isascii():
            continue
        occupied.add(normal.casefold())
        dev.append(dict(id=uid, text=normal, path=str(RAW / "wavs" / (uid + ".wav"))))
    def order(s):
        return hashlib.sha256(("lj-template-20261129:" + s).encode()).digest()
    tr = [items[uid] for uid in sorted(train, key=order)[:144]]
    dev = sorted(dev, key=lambda rec: order(rec["id"]))[:16]
    assert len(dev) == 16
    return tr, dev, [items[uid] for uid in test]


def read_ref(rec):
    sr, pcm = wavfile.read(REPO_ROOT / rec["path"])
    assert pcm.ndim == 1 and pcm.dtype == np.int16
    wav = pcm.astype(float)/32768
    if sr != SR:
        assert sr == 22050
        wav = resample_poly(wav, 160, 147)
    return normalized(wav)


def normalized(wav):
    return _rms_norm(_active_slice(wav, None, None), target_dbfs=-20)


def logmel(wav):
    n = (len(wav) + HOP - 1) // HOP
    window = 600
    padded = np.pad(wav, (window//2, window))
    frames = np.lib.stride_tricks.sliding_window_view(padded, window)[::HOP][:n]
    frames = (frames - frames.mean(axis=1, keepdims=True)) * np.hamming(window)
    power = abs(np.fft.rfft(frames, n=NFFT))**2 @ FILTERS.T
    mel_db = 10*np.log10(np.maximum(power, 1e-12))
    level = 10*np.log10(np.maximum(np.sum(power, axis=1), 1e-12))
    return mel_db - mel_db.mean(axis=1, keepdims=True), level - np.percentile(level, 85.)


def align(left, right):
    # Monotone DTW on a 10-ms clock. Symmetric non-diagonal penalty limits one-to-many repetitions.
    n, m = len(left), len(right)
    costs = cdist(left, right) / np.sqrt(left.shape[1])
    costs[np.abs(np.linspace(0, 1, n)[:, None] - np.linspace(0, 1, m)) > .22] = np.inf
    table = np.full((n+1, m+1), np.inf)
    table[0, 0] = 0
    parents = np.zeros((n, m), dtype=np.uint8)
    for k in range(n+m-1):
        i = np.arange(max(0, k-m+1), min(n, k+1))
        j = k-i
        choices = np.stack([table[i, j], table[i, j+1]+.45, table[i+1, j]+.45])
        parents[i, j] = choices.argmin(axis=0)
        table[i+1, j+1] = costs[i, j] + choices.min(axis=0)
    assert np.isfinite(table[-1, -1])
    i, j = n-1, m-1
    rows, cols = [], []
    while i >= 0 and j >= 0:
        rows.append(i)
        cols.append(j)
        choice = parents[i, j]
        i -= int(choice != 2)
        j -= int(choice != 1)
    return np.bincount(rows, weights=cols) / np.bincount(rows)


def train_pair(rec):
    uid = rec["id"]
    seed = zlib.crc32(uid.encode())
    ctrl, plans = native_input(rec["text"], seed)
    if rec.get("context_source"):
        from exp_20_pybot_larynx.clone.lj_context_templates import context_control
        ctrl = context_control(rec["text"], ctrl, plans, k=24, keep_fine=.15, mix_source=.8,
                               keep_level=.1, exclude_uid=uid)
    wav = synthesize_larynx_v2(ctrl, seed=seed)
    pred, pred_level = logmel(wav)
    true, real_level = logmel(read_ref(rec))
    def features(shape, level):
        return np.column_stack([shape, np.repeat(np.clip(level[:, None], -36, 0), 4, axis=1)])[::2]
    positions = align(features(pred, pred_level), features(true, real_level))
    source = np.clip(np.interp(np.arange(len(pred)), 2*np.arange(len(positions)), positions*2), 0, len(true)-1)
    lo, hi = np.floor(source).astype(int), np.ceil(source).astype(int)
    frac = source-lo
    targets = true[lo]*(1-frac[:, None]) + true[hi]*frac[:, None] - pred
    gains = real_level[lo]*(1-frac) + real_level[hi]*frac - pred_level
    x, phones = predictors(ctrl, plans)
    keep = (phones != "sil") & (pred_level > -35) & (real_level[lo] > -35)
    keep[1::2] = False
    y = np.column_stack([np.clip(targets, -24., 24.), np.clip(gains, -18., 18.)])
    return x[keep], phones[keep], y[keep].astype(np.float32)


def fit(tr, workers, name="model.npz"):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        pairs = []
        for i, block in enumerate(pool.map(train_pair, tr, chunksize=2), 1):
            pairs.append(block)
            if i % 20 == 0:
                print("fit", i, "/", len(tr), flush=True)
    x, phones, y = (np.concatenate(parts) for parts in zip(*pairs))
    model = Calibration.fit(x, phones, y)
    OUT.mkdir(parents=True, exist_ok=True)
    model.save(OUT / name)


def metric_features(wav):
    _, mel = _extract_mfcc_and_logmel(wav, sr=SR)
    return mel - mel.mean(axis=1, keepdims=True)


def score_one(job):
    rec, seed, configs = job
    ctrl, plans = native_input(rec["text"], seed)
    model = Calibration.load(OUT / "model.npz")
    generated = {}
    for label, (strength, level_strength) in configs.items():
        changed = model.correct(ctrl, plans, strength=strength, level_strength=level_strength) if strength else ctrl
        wav = normalized(synthesize_larynx_v2(changed, seed=seed))
        generated[label] = metric_features(wav)
    reference = metric_features(read_ref(rec))
    scores = {k: float(_dtw_mean_l2(reference, s)/np.sqrt(MEL_BANDS)) for k, s in generated.items()}
    return dict(uid=rec["id"], text=rec["text"], seed=seed, scores_db=scores)


def evaluate(records, configs, workers, *, chapter50=False):
    previous_seeds = {}
    if chapter50:
        original = json.loads((EXP_DIR / "samples/native_lj_base_floor/scores.json").read_text("utf8"))
        previous_seeds = {row["uid"]: row["seed"] for row in original["rows"]}
    jobs = [(rec, previous_seeds.get(rec["id"], SEED+100+i), configs) for i, rec in enumerate(records)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(score_one, jobs))


def write(name, data):
    (OUT/name).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "fit-context", "dev", "test", "all"))
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    tr, dev, test = dataset()
    if args.stage == "fit-context":
        fit([{**r, "context_source":True} for r in tr], args.workers, "context_model.npz")
    if args.stage in ("fit", "all"):
        fit(tr, args.workers)
        write("split.json", dict(train=[r["id"] for r in tr], dev=[r["id"] for r in dev], test=[r["id"] for r in test]))
    if args.stage in ("dev", "all"):
        rows = evaluate(dev, CONFIGS, args.workers)
        means = {k: float(np.mean([r["scores_db"][k] for r in rows])) for k in CONFIGS}
        best = min(means, key=means.get)
        write("dev.json", dict(means_db=means, selected=best, configs=CONFIGS, rows=rows,
                               model_sha256=hashlib.sha256((OUT/"model.npz").read_bytes()).hexdigest()))
        print("DEV", means, "selected", best, flush=True)
    if args.stage in ("test", "all"):
        frozen = json.loads((OUT/"dev.json").read_text("utf8"))
        assert frozen["model_sha256"] == hashlib.sha256((OUT/"model.npz").read_bytes()).hexdigest()
        best = frozen["selected"]
        assert best != "base", "No development improvement; skip the held-out evaluation."
        rows = evaluate(test, {k: frozen["configs"][k] for k in ("base", best)}, args.workers, chapter50=True)
        base = np.array([r["scores_db"]["base"] for r in rows])
        new = np.array([r["scores_db"][best] for r in rows])
        summary = dict(base_mean=float(base.mean()), new_mean=float(new.mean()), paired_mean_drop=float((base-new).mean()),
                       paired_median_drop=float(np.median(base-new)), improved=int(np.sum(new < base)))
        write("test.json", dict(selected=best, params=frozen["configs"][best], summary_db=summary, rows=rows))
        print("TEST", summary, flush=True)


if __name__ == "__main__":
    main()
