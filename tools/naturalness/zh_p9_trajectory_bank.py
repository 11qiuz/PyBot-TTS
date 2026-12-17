"""Build full-rate, text-indexed Mandarin control trajectories (offline only).

The annotation index is only needed at build time. Cache files contain numeric
acoustic parameters, syllable labels, and frame coordinates, never PCM or phase.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import hashlib
import json
import random
import time

import numpy as np

from exp_20_pybot_larynx import EXP_DIR, REPO_ROOT
from exp_20_pybot_larynx.clone.profile import log_env_to_mel_dct
from exp_20_pybot_larynx.larynx.synth_v2 import analyze_true_harmonic_env
from exp_v15_bznsyp_tts.index_bznsyp_v15 import read_bznsyp_wav_24k

ROOT = EXP_DIR / "samples" / "zh_nat_p9" / "trajectory"
AUDIO = REPO_ROOT / "legacy/exp_v15_bznsyp_tts/bznsyp_data/BZNSYP/Wave"
CACHE = ROOT / "analysis"
DIM = 80
VERSION = "p9-motion-1"
SHARD = 48


def eligible():
    from exp_20_pybot_larynx.acoustics.knowledge import get_splits, load_v15_index_cached
    from .zh_nat_p6_bank import collect_p6_zh_excluded_texts, normalize_zh_cjk
    train, dev, held = get_splits()
    index = load_v15_index_cached()
    excluded = collect_p6_zh_excluded_texts()
    p9 = ROOT.parent / "heldout_manifest.json"
    if p9.is_file():
        doc = json.loads(p9.read_text(encoding="utf8"))
        for tgt in doc["targets"].values():
            for row in tgt["ref_tiers"]["60s"]["clips"] + tgt["eval_real"]:
                excluded.add(normalize_zh_cjk(row.get("text", "")))
    meta = index["train_utt_metas"]
    ids = [i for i in train if normalize_zh_cjk(meta[i]["text"]) not in excluded]
    if set(ids) & (set(dev) | set(held) | set(index["heldout_20_ids"])):
        raise ValueError("Non-training utterance in trajectory set")
    random.Random(20261212).shuffle(ids)
    return ids, index


def extract(wav):
    x = read_bznsyp_wav_24k(wav)
    env, f0, voiced, bap = analyze_true_harmonic_env(x)
    mel = log_env_to_mel_dct(env, n_dim=DIM)
    level = 10 * np.log10(1e-15 + np.mean(np.exp(2 * env), axis=1))
    return np.column_stack((np.where(voiced, f0, 0), level, bap, mel)).astype(np.float16)


def _part(task):
    ix, ids = task
    path = CACHE / f"bz_{ix:04d}.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as z:
            if z["ids"].tolist() == ids and str(z["version"]) == VERSION:
                return ix, int(z["offsets"][-1])
        raise ValueError(f"Different cache schema or split in {path}")
    waves = [extract(AUDIO / f"{uid}.wav") for uid in ids]
    offsets = np.cumsum([0] + list(map(len, waves)), dtype=np.int32)
    frames = np.concatenate(waves)
    if not np.isfinite(frames).all():
        raise ValueError(f"Non-finite acoustic features in {ix}")
    temp = path.with_suffix(".partial.npz")
    np.savez(temp, frames=frames, ids=np.array(ids), offsets=offsets, version=np.array(VERSION))
    temp.replace(path)
    return ix, int(offsets[-1])


def build(workers):
    start = time.monotonic()
    ids, _ = eligible()
    CACHE.mkdir(parents=True, exist_ok=True)
    tasks = [(j // SHARD, ids[j:j + SHARD]) for j in range(0, len(ids), SHARD)]
    print(f"Analysing {len(ids)} utterances in {len(tasks)} parts", flush=True)
    done, nframes = 0, 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = {pool.submit(_part, t): t for t in tasks}
        for job in as_completed(jobs):
            _, frames = job.result()
            done += 1
            nframes += frames
            if done <= 3 or done % 10 == 0 or done == len(tasks):
                print(f"{done}/{len(tasks)}  {nframes} frames  {time.monotonic()-start:.1f}s", flush=True)
    manifest = dict(version=VERSION, n=len(ids), nframes=nframes, dim=DIM,
                    split_hash=hashlib.sha256("\n".join(ids).encode()).hexdigest())
    (CACHE / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=10)
    build(parser.parse_args().workers)
