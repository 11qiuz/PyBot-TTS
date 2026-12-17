"""Compare pooled feature distributions to Real_Ref and check speaker/text splits."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist, pdist

from .collect import LAYERS, load_entry
from .common import DEFAULT_OUT, SPEAKERS, load_manifest, save

MODES = ("raw", "cmn", "d1", "d2")
RIDGE = 0.001
SPLITS = (*SPEAKERS, "odd", "even")


def transform(x, active, mode):
    if mode == "raw":
        return x[active]
    if mode == "cmn":
        kept = x[active]
        return kept - kept.mean(axis=0)
    order = {"d1": 1, "d2": 2}[mode]
    windows = np.lib.stride_tricks.sliding_window_view(active, order + 1)
    return np.diff(x, n=order, axis=0)[np.all(windows, axis=1)]


def pca(ref, dim=64):
    x = np.concatenate(ref).astype(np.float64)
    mean = x.mean(axis=0)
    x -= mean
    _, basis = np.linalg.eigh(x.T @ x)
    return mean, basis[:, -dim:]


def gaussian(z):
    mu = z.mean(axis=0)
    c = z - mu
    return mu, c.T @ c / (len(c) - 1) + np.eye(len(mu)) * RIDGE


def psd_root(a):
    w, v = np.linalg.eigh((a + a.T) * 0.5)
    return (v * np.sqrt(w.clip(min=0))) @ v.T


def fad(mu, cov, ref_mu, ref_cov, ref_root):
    # A symmetric product avoids discarding imaginary parts of a non-symmetric sqrtm.
    core = ref_root @ cov @ ref_root
    s = np.sqrt(np.linalg.eigvalsh((core + core.T) * 0.5).clip(min=0))
    return max(0.0, float(np.sum((mu - ref_mu) ** 2) + cov.trace() + ref_cov.trace() - 2 * s.sum()))


def subset(z, count=800):
    return z[np.linspace(0, len(z) - 1, min(count, len(z))).astype(int)]


def kernel_mean(d2, sigma2):
    return float(np.mean([np.exp(-d2 / (2 * sigma2 * s)).mean() for s in (0.5, 1.0, 2.0)]))


class Reference:
    """All scales and projections come from the reference split alone."""

    def __init__(self, z):
        self.mu, self.cov = gaussian(z)
        self.root = psd_root(self.cov)
        self.inv = np.linalg.inv(self.cov)
        self.bank = subset(z)
        dist = pdist(self.bank, metric="sqeuclidean")
        self.sigma2 = max(float(np.median(dist)), 1e-9)
        self.kxx = kernel_mean(dist, self.sigma2)

    def distances(self, z):
        values = z - self.mu
        return np.sqrt(np.maximum(0.0, ((values @ self.inv) * values).sum(axis=1)))

    def measure(self, z, same=False):
        if same:
            return dict(FAD=0.0, MMD=0.0)
        mu, cov = gaussian(z)
        bank = subset(z)
        kyy = kernel_mean(pdist(bank, metric="sqeuclidean"), self.sigma2)
        kxy = kernel_mean(cdist(self.bank, bank, metric="sqeuclidean"), self.sigma2)
        return dict(
            FAD=fad(mu, cov, self.mu, self.cov, self.root), MMD=(self.kxx + kyy - 2 * kxy) * 1000.0
        )


def indices(rows, split):
    if split in SPEAKERS:
        return [i for i, r in enumerate(rows) if r["sp"] == split]
    if split not in ("odd", "even"):
        raise ValueError(split)
    # Parity counts from one within each speaker, independently of utterance duration.
    counts = {}
    result = []
    for i, row in enumerate(rows):
        sp = row["sp"]
        counts[sp] = counts.get(sp, 0) + 1
        if counts[sp] % 2 == int(split == "odd"):
            result.append(i)
    return result


def layer_scores(mf, records, mode):
    transformed = {g: [transform(x, m, mode) for x, m in xs] for g, xs in records.items()}
    if min(len(x) for xs in transformed.values() for x in xs) < 4:
        raise ValueError("Insufficient contiguous active frames")
    mean, basis = pca(transformed["Real_Ref"])
    projected = {g: [(x - mean) @ basis for x in xs] for g, xs in transformed.items()}
    ref = Reference(np.concatenate(projected["Real_Ref"]))
    subrefs = {
        sp: Reference(np.concatenate([projected["Real_Ref"][i] for i in indices(mf["Real_Ref"], sp)]))
        for sp in SPEAKERS
    }
    scores, splits, scores_utt = {}, {}, {}
    for group, arrays in projected.items():
        md = [float(ref.distances(z).mean()) for z in arrays]
        scores_utt[group] = md
        scores[group] = ref.measure(np.concatenate(arrays), same=group == "Real_Ref")
        scores[group]["MD_MEAN"] = float(
            np.mean([np.mean([md[i] for i in indices(mf[group], sp)]) for sp in SPEAKERS])
        )
        splits[group] = {}
        for split in SPEAKERS if group.startswith("Real_") else SPLITS:
            ids = indices(mf[group], split)
            reference = subrefs.get(split, ref)
            sub = np.concatenate([arrays[i] for i in ids])
            splits[group][split] = reference.measure(sub, same=group == "Real_Ref")
            splits[group][split]["MD_MEAN"] = float(np.mean([md[i] for i in ids]))
    return scores, splits, scores_utt


def build(out, layers=LAYERS, mf=None, output=None):
    start = time.monotonic()
    if mf is None:
        mf = load_manifest(out)
    output = output or out / "features"
    for layer in layers:
        stage = "whisper" if layer == "Whisper_Enc" else "w2v"
        records = {}
        for group, rows in mf.items():
            records[group] = []
            for row in rows:
                raw = load_entry(out, stage, row)
                records[group].append((raw[layer], raw["mask"]))
        for mode in MODES[:3] if stage == "whisper" else MODES:
            scores, splits, md = layer_scores(mf, records, mode)
            save(
                output / f"{layer}_{mode}.json",
                dict(
                    values=scores,
                    splits=splits,
                    md_utterances=md,
                    inputs={g: [r["sha256"] for r in rows] for g, rows in mf.items()},
                ),
            )
            print(f"{layer}_{mode} {time.monotonic() - start:.1f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--layers", nargs="+", choices=LAYERS, default=LAYERS)
    args = parser.parse_args()
    build(args.out.resolve(), args.layers)
