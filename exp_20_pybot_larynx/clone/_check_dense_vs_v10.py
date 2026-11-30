"""Confirm dense and v10 really are different renders, and size that difference.

If dense rendered the same wav as v10, the flat identity axis would just mean "two
names, one output". If they differ audibly but sit at the same point on the identity
axis, the finding is sharper: the transport changes the sound without moving identity.
"""
from __future__ import annotations

import json

import numpy as np

from exp_20_pybot_larynx.clone import bilingual_id_common as C


def main():
    man = C.load_manifest()
    key = C.by_key(man)
    n = 200
    load = {}
    for branch in ("v10", "dense"):
        idx = json.loads((C.OUT / "renders" / branch / f"n{n}" / "index.json").read_text(encoding="utf8"))
        load[branch] = {(r["speaker"], r["sentence"]): C.REPO / r["path"] for r in idx}

    print("dense vs v10 on the same sentence: are the files different, and where?\n")
    rows = []
    for spk in C.SPEAKERS:
        for sid in sorted({s for (sp, s) in load["v10"] if sp == spk}):
            a = C.read_wav_24k(load["v10"][(spk, sid)])
            b = C.read_wav_24k(load["dense"][(spk, sid)])
            dur_a, dur_b = len(a) / C.SR, len(b) / C.SR
            d = C.speaker_distance(a, b)
            rows.append({"speaker": spk, "sentence": sid, "dist": d,
                         "dur_v10": dur_a, "dur_dense": dur_b})
    for spk in C.SPEAKERS:
        sub = [r for r in rows if r["speaker"] == spk]
        d = np.array([r["dist"] for r in sub])
        print(f"{spk}: dense-vs-v10 shape distance median {np.median(d):.3f}, "
              f"min {d.min():.3f}, max {d.max():.3f}")
        print(f"     duration v10 {np.median([r['dur_v10'] for r in sub]):.2f}s vs "
              f"dense {np.median([r['dur_dense'] for r in sub]):.2f}s")

    # Same comparison across readers, for scale: how big is 0.3 vs the real gap?
    ref_gap = []
    for sid in [s for (sp, s) in load["v10"] if sp == "bdl"][:40]:
        a = C.read_wav_24k(C.REPO / key[("bdl", sid)]["path"])
        b = C.read_wav_24k(C.REPO / key[("rms", sid)]["path"])
        ref_gap.append(C.speaker_distance(a, b))
    print(f"\nfor scale, real bdl-vs-rms distance on the same words: {np.median(ref_gap):.3f}")
    print(f"dense-vs-v10 distance is about "
          f"{np.median([r['dist'] for r in rows]) / np.median(ref_gap):.2f}x that.")


if __name__ == "__main__":
    main()
