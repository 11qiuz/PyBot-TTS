"""Score the identity test: own-reference vs swapped-reference, per speaker, per branch.

For every rendered sentence two numbers are produced:
  own      distance(render, THAT reader's real recording of the same words)
  swapped  distance(render, the OTHER reader's real recording of the same words)

The reported quantity is the margin `swapped - own`, in the same units as the shape
distance. A positive margin means the render sits closer to the reader it was built
for. Each branch is scored separately and each speaker is reported separately, so one
reader improving cannot hide the other regressing.

The C0 branch runs the identical scoring on analyser-resynthesised speech; it is the
gate that decides whether this measurement can identify a speaker at all.

    python -m exp_20_pybot_larynx.clone.score_bilingual_id --n-enroll 200
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from exp_20_pybot_larynx.clone import bilingual_id_common as C

BRANCHES = ("v10", "dense", "c0")


def branch_dir(branch: str, n_enroll: int) -> Path:
    return C.OUT / "renders" / branch / f"n{n_enroll}"


def load_branch(branch: str, n_enroll: int) -> dict[tuple[str, str], Path]:
    idx = json.loads((branch_dir(branch, n_enroll) / "index.json").read_text(encoding="utf8"))
    return {(r["speaker"], r["sentence"]): C.REPO / r["path"] for r in idx}


def score_branch(rows, key, n_enroll: int):
    """Per-speaker own/swapped distances for one branch."""
    out: dict[str, list[dict]] = {s: [] for s in C.SPEAKERS}
    for (spk, sid), path in sorted(rows.items()):
        if spk not in out:
            continue
        other = [s for s in C.SPEAKERS if s != spk][0]
        own_ref = key.get((spk, sid))
        swp_ref = key.get((other, sid))
        if own_ref is None or swp_ref is None:
            continue
        render = C.read_wav_24k(path)
        own = C.speaker_distance(render, C.read_wav_24k(own_ref["path"]))
        swp = C.speaker_distance(render, C.read_wav_24k(swp_ref["path"]))
        out[spk].append({"sentence": sid, "own": own, "swapped": swp,
                         "margin": swp - own, "picks_own": bool(own < swp)})
    return out


def summarise(records: list[dict]) -> dict:
    if not records:
        return {"n": 0}
    own = np.array([r["own"] for r in records])
    swp = np.array([r["swapped"] for r in records])
    margin = np.array([r["margin"] for r in records])
    picks = np.array([r["picks_own"] for r in records])
    rng = np.random.default_rng(11)
    boot = np.array([margin[rng.integers(0, len(margin), len(margin))].mean()
                     for _ in range(4000)])
    return {
        "n": len(records),
        "own_median": float(np.median(own)),
        "swapped_median": float(np.median(swp)),
        "margin_mean": float(margin.mean()),
        "margin_median": float(np.median(margin)),
        "margin_ci_low": float(np.percentile(boot, 2.5)),
        "margin_ci_high": float(np.percentile(boot, 97.5)),
        "picks_own_rate": float(picks.mean()),
        "picks_own_count": int(picks.sum()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-enroll", type=int, default=200)
    args = ap.parse_args()

    man = C.load_manifest()
    key = C.by_key(man)
    result = {"n_enroll": args.n_enroll, "branches": {}, "passes": {}}

    for branch in BRANCHES:
        d = branch_dir(branch, args.n_enroll)
        if not (d / "index.json").is_file():
            print(f"[skip] {branch}: not rendered")
            continue
        per_spk = score_branch(load_branch(branch, args.n_enroll), key, args.n_enroll)
        result["branches"][branch] = {}
        print(f"\n=== {branch} (n_enroll={args.n_enroll}) ===")
        print("speaker  n   own    swap   margin   CI            picks_own")
        for spk in C.SPEAKERS:
            s = summarise(per_spk[spk])
            result["branches"][branch][spk] = s
            result["branches"][branch][spk]["records"] = per_spk[spk]
            if not s["n"]:
                print(f"{spk:8s} 0   -")
                continue
            print(f"{spk:8s} {s['n']:2d}  {s['own_median']:.3f}  {s['swapped_median']:.3f}  "
                  f"{s['margin_mean']:+.3f}  [{s['margin_ci_low']:+.3f},{s['margin_ci_high']:+.3f}]  "
                  f"{s['picks_own_count']}/{s['n']}")
        pooled = [r for spk in C.SPEAKERS for r in per_spk[spk]]
        result["branches"][branch]["pooled"] = summarise(pooled)
        p = result["branches"][branch]["pooled"]
        if p["n"]:
            print(f"pooled   {p['n']:2d}  {p['own_median']:.3f}  {p['swapped_median']:.3f}  "
                  f"{p['margin_mean']:+.3f}  [{p['margin_ci_low']:+.3f},{p['margin_ci_high']:+.3f}]  "
                  f"{p['picks_own_count']}/{p['n']}")

    out = C.OUT / f"scores_n{args.n_enroll}.json"
    out.write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf8")
    print("\nwritten:", out)


if __name__ == "__main__":
    main()
