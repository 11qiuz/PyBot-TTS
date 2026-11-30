"""The honest test: does the render's identity axis point the same way as the real audio?

The paired own-vs-swapped margin is confounded. For each sentence both renders are
scored against the same two real recordings, so margin(bdl) + margin(rms) is
identically 0 by construction whenever the two renders are similar. A "+0.14 for bdl,
-0.13 for rms" pattern therefore does NOT mean bdl improved and rms regressed; it
means the render centroid sits at a fixed place between the two real voices, and that
place happens to be nearer the rms-style side. Any conclusion drawn from the sign of a
single speaker's margin is invalid on its own.

What survives the confound is the *direction* of the axis and its length relative to
the real axis:

  axis_render = d(render_rms, render_bdl) direction in a fixed feature space
  axis_real   = d(real_rms,   real_bdl)

A renderer that carries identity would reproduce the real axis direction with a
substantial magnitude. We measure:
  * cosine similarity between the render axis and the real axis (direction agreement)
  * magnitude ratio |axis_render| / |axis_real| (how much of the separation survives)
  * per-speaker position along the real axis, expressed in standard deviations of the
    real speakers' own spread, so "where does this render fall" has a scale

Everything here is computed in a fixed feature space (mean log-mel over voiced frames
plus log-f0), so distances are comparable across branches.

    python -m exp_20_pybot_larynx.clone.probe_identity_axis --n-enroll 200
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from exp_20_pybot_larynx.clone import bilingual_id_common as C

BRANCHES = ("c0", "v10", "dense")


def utterance_vector(x: np.ndarray) -> np.ndarray | None:
    """Fixed-length identity descriptor: mean log-mel shape plus log f0.

    Per-frame mean is removed by mel_logspec, so this vector describes vocal-tract
    shape; log f0 is appended because speakers differ in pitch too. All branches and
    all references go through this same function, which is what makes the axes
    comparable.
    """
    act = C.active_region(x)
    m = C.mel_logspec(act)
    v = C.voiced_mask(act)
    if len(m) < 2 or v.sum() < 2:
        return None
    mel = m[v].mean(axis=0)
    mel = mel - mel.mean()
    mel = mel / (np.linalg.norm(mel) + 1e-9)
    f0 = _median_f0(act)
    return np.concatenate([mel, [np.log(max(f0, 60.0)) * 0.5]])


def _median_f0(x: np.ndarray, sr: int = C.SR) -> float:
    """Autocorrelation-free f0 estimate on the strongly voiced frames."""
    from exp_20_pybot_larynx.clone.verify_clone_melcd import _active_slice  # noqa: F401
    y = np.asarray(x, dtype=np.float64)
    hop, win = 240, 1024
    if len(y) < win:
        return 120.0
    n = 1 + (len(y) - win) // hop
    frames = np.stack([y[i * hop:i * hop + win] * np.hanning(win) for i in range(n)])
    energy = np.mean(frames ** 2, axis=1)
    keep = energy >= np.percentile(energy, 80)
    frames = frames[keep]
    if not len(frames):
        return 120.0
    lags = []
    lo, hi = int(sr / 350), int(sr / 70)
    for fr in frames:
        fr = fr - fr.mean()
        ac = np.correlate(fr, fr, mode="full")[len(fr) - 1:]
        if ac[0] <= 0:
            continue
        seg = ac[lo:hi]
        if not len(seg):
            continue
        lag = lo + int(np.argmax(seg))
        if 1.0 / lag > 0 and ac[lag] / ac[0] > 0.25:
            lags.append(lag)
    if not lags:
        return 120.0
    return float(sr / np.median(lags))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-enroll", type=int, default=200)
    args = ap.parse_args()
    n = args.n_enroll

    man = C.load_manifest()
    key = C.by_key(man)
    sids = sorted({it["sentence"] for it in C.items(man, "bdl", "test")} &
                  {it["sentence"] for it in C.items(man, "rms", "test")})
    print(f"paired test sentences: {len(sids)}")

    print("\nBuilding reference vectors from real recordings...", flush=True)
    ref = {"bdl": {}, "rms": {}}
    for sid in sids:
        for spk in C.SPEAKERS:
            ref[spk][sid] = utterance_vector(C.read_wav_24k(C.REPO / key[(spk, sid)]["path"]))

    ok = [s for s in sids if ref["bdl"][s] is not None and ref["rms"][s] is not None]
    print(f"usable: {len(ok)}")
    real_axis_per = [ref["rms"][s] - ref["bdl"][s] for s in ok]
    real_axis = np.mean(real_axis_per, axis=0)
    real_axis_len = float(np.linalg.norm(real_axis))
    # spread of real speakers around their own centroid, along the real axis
    unit = real_axis / max(real_axis_len, 1e-9)
    spread = np.std([np.dot(ref["bdl"][s], unit) for s in ok] +
                    [np.dot(ref["rms"][s], unit) for s in ok])
    print(f"real axis length {real_axis_len:.4f}, per-speaker axis spread {spread:.4f}")

    result = {"n_enroll": n, "n_sentences": len(ok),
              "real_axis_len": real_axis_len, "real_spread": float(spread), "branches": {}}

    for branch in BRANCHES:
        d = C.OUT / "renders" / branch / f"n{n}" / "index.json"
        if not d.is_file():
            continue
        idx = json.loads(d.read_text(encoding="utf8"))
        paths = {(r["speaker"], r["sentence"]): C.REPO / r["path"] for r in idx}
        vec = {"bdl": {}, "rms": {}}
        for spk in C.SPEAKERS:
            for sid in ok:
                p = paths.get((spk, sid))
                if p is not None:
                    vec[spk][sid] = utterance_vector(C.read_wav_24k(p))
        both = [s for s in ok if vec["bdl"].get(s) is not None and vec["rms"].get(s) is not None]
        if not both:
            print(f"{branch}: nothing to score")
            continue

        axis_per = [vec["rms"][s] - vec["bdl"][s] for s in both]
        axis = np.mean(axis_per, axis=0)
        axis_len = float(np.linalg.norm(axis))
        cos = float(np.dot(axis, real_axis) / (axis_len * real_axis_len + 1e-12))

        # position of each render along the REAL axis, in units of real-spread
        pos = {}
        for spk in C.SPEAKERS:
            vals = [np.dot(vec[spk][s], unit) for s in both]
            pos[spk] = (float(np.mean(vals)), float(np.std(vals)))
        ref_pos = {spk: float(np.mean([np.dot(ref[spk][s], unit) for s in both]))
                   for spk in C.SPEAKERS}

        result["branches"][branch] = {
            "n": len(both),
            "axis_len": axis_len,
            "mag_ratio": axis_len / max(real_axis_len, 1e-9),
            "cos_to_real": cos,
            "render_pos": pos,
            "real_pos": ref_pos,
        }
        print(f"\n=== {branch} (n={len(both)}) ===")
        print(f"  render axis length {axis_len:.4f}  ->  {axis_len / real_axis_len:.2f}x the real axis")
        print(f"  cosine to real axis: {cos:+.3f}")
        print(f"  position along real axis (real bdl {ref_pos['bdl']:+.3f}, rms {ref_pos['rms']:+.3f}):")
        for spk in C.SPEAKERS:
            m, sd = pos[spk]
            gap = (m - ref_pos[spk]) / max(spread, 1e-9)
            print(f"    {spk} render at {m:+.3f} (sd {sd:.3f}), "
                  f"{gap:+.2f} spread-units from its own real voice")

    out = C.OUT / f"identity_axis_n{n}.json"
    out.write_text(json.dumps(result, indent=1), encoding="utf8")
    print("\nwritten:", out)


if __name__ == "__main__":
    main()
