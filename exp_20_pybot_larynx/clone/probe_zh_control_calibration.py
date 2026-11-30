"""Fit train-recording corrections to the native Mandarin acoustic controls."""

from __future__ import annotations

import hashlib
import json
from unittest.mock import patch

import numpy as np
from scipy.fft import dct
from scipy.cluster.vq import kmeans2
from scipy.spatial.distance import cdist
from scipy.ndimage import gaussian_filter1d

from exp_20_pybot_larynx import EXP_DIR, N_BINS
from exp_20_pybot_larynx.acoustics.knowledge import get_splits, load_v15_index_cached
from exp_20_pybot_larynx.clone import probe_zh_spectral_calibration as eq
from exp_20_pybot_larynx.clone.probe_english_envelope import (
    alignment_features,
    exchange_envelope,
    frame_map,
    log_level,
)
from exp_20_pybot_larynx.clone.probe_c0_vowel_controls import write_listening_wavs
from exp_20_pybot_larynx.clone.probe_studio_en_base_floor import measured_controls
from exp_20_pybot_larynx.clone.verify_clone_melcd import _rms_norm
from exp_20_pybot_larynx.larynx.synth_v2 import synthesize_larynx_v2
from exp_v15_bznsyp_tts.eval_v15 import _dtw_align_path
from pybot_webui import engine

OUT = EXP_DIR / "samples" / "zh_control_calibration"
BINS = np.unique(
    np.round(
        (np.expm1(np.linspace(0, np.log1p(12000 / 700), 80)) * 700)
        / 12000
        * (N_BINS - 1)
    ).astype(int)
)
B = len(BINS)
INTERP = np.column_stack([np.interp(np.arange(N_BINS), BINS, y) for y in np.eye(B)])
G = 20 / np.log(10)
CASES = {
    "shape": (1, 0, 0, 0, False),
    "shape_level": (1, 0.8, 0, 0, False),
    "joint": (1, 0.8, 0.7, 0.8, False),
    "joint_half": (0.55, 0.5, 0.4, 0.4, False),
    "joint_eq": (1, 0.8, 0.7, 0.8, True),
    "shape_level_eq": (1, 0.8, 0, 0, True),
    "source_eq": (0, 0.8, 0.7, 0.8, True),
    "joint_env_high": (1.35, 0.8, 0.7, 0.8, False),
    "post_eq": (0, 0, 0, 0, True),
}


def capture(studio, uid, text):
    with patch.object(
        engine, "synthesize_larynx_v2", wraps=synthesize_larynx_v2
    ) as voc:
        clip = studio.synthesize_segment(text, clip_id=uid)
    assert (
        voc.call_count == 1
        and clip.n_zh
        and not clip.n_en
        and not clip.params["clone_profile_id"]
    )
    return clip.samples, voc.call_args.args[0], voc.call_args.kwargs


def frame_features(c):
    env = c.log_env[:, BINS] * G
    centered = env - env.mean(axis=1, keepdims=True)
    cep = dct(centered, axis=1, norm="ortho")[:, 1:21]
    ix = np.arange(len(env))
    lvl = log_level(c.log_env).ravel() * G
    lvl -= np.quantile(lvl, 0.80)
    lf0 = np.log2(np.maximum(c.f0_hz, 60) / 240) * 12
    return np.column_stack(
        [
            cep,
            c.voiced,
            lf0,
            lvl,
            c.bap,
            cep[np.maximum(0, ix - 5), :6],
            cep[np.minimum(len(ix) - 1, ix + 5), :6],
        ]
    )


def train_sample(studio, uid, text, ref):
    wav, base, _ = capture(studio, uid, text)
    target = measured_controls(ref)
    f, active = alignment_features(wav, base)
    g, _ = alignment_features(ref, target)
    a, b = _dtw_align_path(f, g)
    mapping = frame_map(base, target, a, b)
    mask = mapping.valid & active
    x = frame_features(base)[mask]
    ls = log_level(base.log_env).ravel() * G
    lt = mapping.sample(log_level(target.log_env)).ravel() * G
    dl = lt - ls
    dl -= np.median(dl[mask])
    e = (mapping.sample(target.log_env[:, BINS]) - base.log_env[:, BINS]) * G
    e -= e.mean(axis=1, keepdims=True)
    f0 = (
        mapping.sample(np.log2(np.maximum(target.f0_hz, 60)))
        - np.log2(np.maximum(base.f0_hz, 60))
    ) * 12
    f0[~base.voiced] = 0
    y = np.column_stack(
        [
            np.clip(e, -27, 27),
            np.clip(dl, -15, 15),
            np.clip(f0, -8, 8),
            mapping.sample(target.bap) - base.bap,
        ]
    )
    return x, y[mask]


def design(x, centers):
    kernels = np.exp(-np.minimum(35, cdist(x[:, :20], centers, "sqeuclidean") / 16))
    return np.column_stack([np.ones(len(x)), x, kernels])


def fit(x, y):
    mean = x.mean(axis=0)
    std = np.maximum(x.std(axis=0), 0.02)
    x = np.clip((x - mean) / std, -4, 4)
    rng = np.random.default_rng(711)
    centers, _ = kmeans2(
        x[rng.choice(len(x), min(len(x), 8000), replace=False), :20],
        96,
        iter=15,
        minit="++",
        seed=711,
    )
    mat = design(x, centers)
    penalty = np.eye(mat.shape[1]) * len(mat) * 0.001
    penalty[0, 0] = 1e-8
    co = np.linalg.solve(mat.T @ mat + penalty, mat.T @ y)
    return dict(mean=mean, std=std, centers=centers, coef=co)


def correction(c, params):
    x = np.clip((frame_features(c) - params["mean"]) / params["std"], -4, 4)
    return gaussian_filter1d(design(x, params["centers"]) @ params["coef"], 1.0, axis=0)


def change_controls(c, delta, spec, energy, pitch, noise):
    level = log_level(c.log_env).ravel() * G
    mask = level > np.quantile(level, 0.9) - 40
    cnew = c.copy()
    if spec:
        env = c.log_env + (np.clip(delta[:, :B] * spec, -16, 16) @ INTERP.T) / G
        cnew = exchange_envelope(c, env, mask)
    cnew.log_env[mask] += np.clip(delta[mask, B] * energy, -10, 10)[:, None] / G
    vp = mask & c.voiced & (c.f0_hz > 50)
    cnew.f0_hz[vp] *= 2 ** (np.clip(delta[vp, B + 1] * pitch, -5, 5) / 12)
    cnew.bap[vp] = np.clip(cnew.bap[vp] + delta[vp, B + 2 :] * noise, 0, 1)
    return cnew


def evaluate(studio, ids, metas, params, labels, eq_params, keep_audio=False):
    rows = []
    listening = []
    for uid in ids:
        text = metas[uid]["text"]
        wav, c, kw = capture(studio, uid, text)
        delta = correction(c, params)
        sounds = dict(baseline=wav)
        for label in labels:
            spec, energy, pitch, noise, with_eq = CASES[label]
            new = change_controls(c, delta, spec, energy, pitch, noise)
            raw = synthesize_larynx_v2(new, **kw)
            out = engine.normalize_audio(raw)
            if with_eq:
                out = eq.apply_calibration(out, eq_params, mode="local", strength=1.4)
            sounds[label] = out
        ref_path = EXP_DIR.parent / "legacy" / metas[uid]["wav_path"]
        ref = _rms_norm(
            eq._active_slice(eq.read_bznsyp_wav_24k(ref_path), None, None),
            target_dbfs=-20,
        )
        scores = {k: eq.score(w, ref) for k, w in sounds.items()}
        rows.append(dict(uid=uid, **scores))
        if keep_audio and len(rows) <= 2:
            folder = OUT / "listening"
            folder.mkdir(exist_ok=True)
            tracks = {
                "recording": ref,
                **{
                    label: eq._active_slice(w, None, None)
                    for label, w in sounds.items()
                },
            }
            write_listening_wavs(folder, uid, tracks)
            files = {label: f"{uid}_{label}.wav" for label in tracks}
            listening.append(dict(uid=uid, text=text, files=files, scores_db=scores))
    if listening:
        (OUT / "listening" / "manifest.json").write_text(
            json.dumps(listening, ensure_ascii=False, indent=2), encoding="utf8"
        )
    return rows


def means(rows):
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k != "uid"}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    protocol = json.loads((eq.OUT / "dev_lock.json").read_text("utf8"))
    train = protocol["train"]
    dev = [r["uid"] for r in protocol["dev_rows"]]
    _, all_dev, held = get_splits()
    confirm = [u for u in all_dev if u not in set(dev)]
    assert len(confirm) == 44 and not set(train) & (set(held) | set(all_dev))
    idx = load_v15_index_cached()
    meta = idx["train_utt_metas"]
    studio = engine.LarynxStudioEngine()
    studio.ensure_ready()
    xy = []
    for i, u in enumerate(train):
        with np.load(eq.OUT / "pairs" / f"{u}.npz") as cache:
            xy.append(train_sample(studio, u, meta[u]["text"], cache["ref"]))
        if (i + 1) % 20 == 0:
            print("training", i + 1, flush=True)
    x, y = map(np.concatenate, zip(*xy))
    params = fit(x, y)
    np.savez(OUT / "profile.npz", **params)
    with np.load(eq.OUT / "profile.npz") as f:
        eq_params = dict(f)
    devrows = evaluate(studio, dev, meta, params, CASES, eq_params)
    devmeans = means(devrows)
    winner = min(CASES, key=devmeans.get)
    lock = dict(
        train=train,
        dev=devrows,
        dev_means=devmeans,
        winner=winner,
        config=CASES[winner],
        profile_sha256=hashlib.sha256((OUT / "profile.npz").read_bytes()).hexdigest(),
    )
    (OUT / "dev_lock.json").write_text(json.dumps(lock, indent=2), "utf8")
    print("locked", devmeans, winner, flush=True)
    for group, ids, md in [
        ("unseen_dev", confirm, meta),
        ("held", held, idx["held_utt_metas"]),
    ]:
        rows = evaluate(
            studio, ids, md, params, [winner], eq_params, keep_audio=group == "held"
        )
        stats = means(rows)
        lock[group] = dict(
            rows=rows,
            means=stats,
            improved=sum(r[winner] < r["baseline"] for r in rows),
        )
        (OUT / "summary.json").write_text(json.dumps(lock, indent=2), "utf8")
        print(group, stats, lock[group]["improved"], flush=True)


if __name__ == "__main__":
    main()
