"""Sensitivity of the shortlisted frame-difference distance to sampling and projection."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .collect import load_entry
from .common import DEFAULT_OUT, SPEAKERS, TRAPS, VERSIONS, load_manifest, save
from .distribution import fad, gaussian, pca, psd_root, transform
from .replicate import SIZES, groups_for

REF = "Real_Ref"


def distances(x):
    """Evaluate all arms against the same active-frame reference."""
    mu, cov = gaussian(x[REF])
    root = psd_root(cov)
    return {g: fad(*gaussian(z), mu, cov, root) for g, z in x.items() if g != REF}


def balanced(z, mf, repeats=50):
    """Sample the same number of frames for each voice and arm, without replacement."""
    by_voice = {
        g: [np.concatenate([a for a, r in zip(arr, mf[g]) if r["sp"] == sp]) for sp in SPEAKERS]
        for g, arr in z.items()
    }
    n = min(len(x) for arr in by_voice.values() for x in arr)
    trials = []
    for rep in range(repeats):
        # Reuse uniform ranks for equally long arms so identity transforms stay paired.
        samples = {
            g: np.concatenate(
                [
                    a[np.random.default_rng(20261214 + 4 * rep + i).permutation(len(a))[:n]]
                    for i, a in enumerate(arr)
                ]
            )
            for g, arr in by_voice.items()
        }
        trials.append(distances(samples))
    return dict(frames_per_voice=n, repeats=repeats, scores=trials)


def probe(mf, mats):
    # Use a single, reference-only projection fit. Smaller dimensions are nested.
    mu, basis = pca(mats[REF], 96)
    zs = {g: [(x - mu) @ basis for x in seq] for g, seq in mats.items()}
    dimensions = {
        str(k): distances({g: np.concatenate(seq)[:, -k:] for g, seq in zs.items()})
        for k in (16, 32, 64, 96)
    }
    z = {g: [x[:, -64:] for x in seq] for g, seq in zs.items()}
    prompts = list(dict.fromkeys(r["uid"] for r in mf["CyberV4"]))
    by_prompt = {}
    for uid in prompts:
        group = {
            g: np.concatenate([x for x, r in zip(seq, mf[g]) if g.startswith("Real_") or r["uid"] != uid])
            for g, seq in z.items()
        }
        by_prompt[uid] = distances(group)
    by_speaker = {}
    for sp in SPEAKERS:
        group = {
            g: np.concatenate([x for x, r in zip(seq, mf[g]) if r["sp"] != sp]) for g, seq in z.items()
        }
        by_speaker[sp] = distances(group)
    return dict(
        dimensions=dimensions, remove_prompt=by_prompt, remove_voice=by_speaker, balanced=balanced(z, mf)
    )


def summarize(scores):
    vals = np.array([[s[v] for v in VERSIONS] for s in scores])
    gain = vals[:, 1] - vals[:, 0]
    summary = dict(
        n=len(scores),
        ordered=int(np.sum((gain > 0) & (vals[:, 2] > vals[:, 1]))),
        v4_beats_v3=int(np.sum(gain > 0)),
        v3_minus_v4_range=[float(gain.min()), float(gain.max())],
    )
    if "F5_Direct" in scores[0]:
        sensitivity = [
            max(0.0, max(s["CyberV2"] - s[t] for t in TRAPS)) / (s["CyberV2"] - s["F5_Direct"])
            for s in scores
        ]
        summary.update(
            f5_beats_v4=sum(s["F5_Direct"] < s["CyberV4"] for s in scores),
            filter_range=[min(sensitivity), max(sensitivity)],
        )
    return summary


def run(out):
    mf = load_manifest(out)
    extra = groups_for(out, ["replication.json"])
    result = {}
    for name in SIZES:
        group = {g: mf[g] for g in (REF, "Real_Eval")}
        if name == "dev10":
            group.update({g: mf[g] for g in ("F5_Direct", *VERSIONS, *TRAPS)})
        else:
            group.update({g: extra[f"{name}_{g}"] for g in VERSIONS})
        mats = {}
        for g, rows in group.items():
            mats[g] = []
            for row in rows:
                x = load_entry(out, "w2v", row)
                mats[g].append(transform(x["W2V_L2"], x["mask"], "d1"))
        test = probe(group, mats)
        summary = {
            k: summarize(v["scores"] if k == "balanced" else list(v.values())) for k, v in test.items()
        }
        result[name] = dict(summary=summary, measurements=test)
        print(name, summary, flush=True)
    save(out / "robustness.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    run(parser.parse_args().out)
