"""Diagnose why pooled margins cancel while C0 separates cleanly.

C0 identifies both readers perfectly (80/80) but v10 and dense both give a pooled
margin of zero with opposite signs per speaker. Two explanations are possible:

  a) each render really sits nearest the wrong reader (identity failure), or
  b) the shape metric is dominated by a global per-render offset that pushes every
     render of one reader toward the other reader's real recordings.

This script separates the two by (1) removing each render's own mean before comparing,
and (2) checking whether a single scale/offset term per reader explains the margin.
The point is to decide whether "dense == v10" is a real null result or a metric
artifact, before reporting anything as a verdict.
"""
from __future__ import annotations

import json

import numpy as np

from exp_20_pybot_larynx.clone import bilingual_id_common as C


def distance_no_offset(render: np.ndarray, ref: np.ndarray) -> float:
    """Shape distance after removing each side's own global spectral mean."""
    ra, rb = C.active_region(render), C.active_region(ref)
    ma = C.mel_logspec(ra)[C.voiced_mask(ra)]
    mb = C.mel_logspec(rb)[C.voiced_mask(rb)]
    if len(ma) < 2 or len(mb) < 2:
        return float("nan")
    # mel_logspec already removes the per-frame mean; here remove the per-utterance
    # mean over mel bands as well, so only the relative shape across bands remains.
    ma = ma - ma.mean(axis=0, keepdims=True)
    mb = mb - mb.mean(axis=0, keepdims=True)
    return C.shape_distance(ma, mb)


def spectral_tilt(x: np.ndarray) -> float:
    """Least-squares slope of the mean log-mel spectrum, dB per octave."""
    act = C.active_region(x)
    m = C.mel_logspec(act)[C.voiced_mask(act)]
    if len(m) < 2:
        return float("nan")
    prof = m.mean(axis=0)
    # mel band index -> approximate log frequency
    from exp_20_pybot_larynx.clone.bilingual_id_common import MEL_FMAX, MEL_FMIN, N_MELS
    mels = np.linspace(MEL_FMIN, MEL_FMAX, N_MELS)
    logf = np.log2(mels)
    a, _ = np.polyfit(logf, prof, 1)
    return float(a)


def main():
    man = C.load_manifest()
    key = C.by_key(man)
    n = 200

    print("Per-branch, per-speaker: own/swapped distance with and without the")
    print("per-utterance spectral offset removed.\n")
    rows = []
    for branch in ("c0", "v10", "dense"):
        idx = json.loads((C.OUT / "renders" / branch / f"n{n}" / "index.json").read_text(encoding="utf8"))
        for rec in idx:
            spk, sid = rec["speaker"], rec["sentence"]
            other = [s for s in C.SPEAKERS if s != spk][0]
            own_ref = key[(spk, sid)]["path"]
            swp_ref = key[(other, sid)]["path"]
            render = C.read_wav_24k(C.REPO / rec["path"])
            own = C.read_wav_24k(C.REPO / own_ref)
            swp = C.read_wav_24k(C.REPO / swp_ref)
            rows.append({
                "branch": branch, "speaker": spk, "sentence": sid,
                "own": C.speaker_distance(render, own),
                "swp": C.speaker_distance(render, swp),
                "own_noff": distance_no_offset(render, own),
                "swp_noff": distance_no_offset(render, swp),
                "tilt_render": spectral_tilt(render),
                "tilt_own": spectral_tilt(own),
                "tilt_swp": spectral_tilt(swp),
            })
    out = C.OUT / "diagnostics_n200.json"
    out.write_text(json.dumps(rows, indent=1), encoding="utf8")

    print(f"{'branch':7s} {'spk':4s} {'own':>6s} {'swp':>6s} {'margin':>7s} | "
          f"{'own_nf':>7s} {'swp_nf':>7s} {'marg_nf':>8s} | {'tilt_r':>7s} {'tilt_own':>8s}")
    for branch in ("c0", "v10", "dense"):
        for spk in C.SPEAKERS:
            sub = [r for r in rows if r["branch"] == branch and r["speaker"] == spk]
            own = np.median([r["own"] for r in sub])
            swp = np.median([r["swp"] for r in sub])
            o2 = np.median([r["own_noff"] for r in sub])
            s2 = np.median([r["swp_noff"] for r in sub])
            tr = np.median([r["tilt_render"] for r in sub])
            to = np.median([r["tilt_own"] for r in sub])
            print(f"{branch:7s} {spk:4s} {own:6.3f} {swp:6.3f} {swp - own:+7.3f} | "
                  f"{o2:7.3f} {s2:7.3f} {s2 - o2:+8.3f} | {tr:7.3f} {to:8.3f}")

    print("\nReal-vs-real scale for reference (same words):")
    for spk in C.SPEAKERS:
        other = [s for s in C.SPEAKERS if s != spk][0]
        d = [C.speaker_distance(C.read_wav_24k(C.REPO / key[(spk, sid)]["path"]),
                                C.read_wav_24k(C.REPO / key[(other, sid)]["path"]))
             for sid in [r["sentence"] for r in rows if r["branch"] == "c0" and r["speaker"] == spk][:40]]
        print(f"  {spk} vs {other}: median {np.median(d):.3f}")
    print("\nwritten:", out)


if __name__ == "__main__":
    main()
