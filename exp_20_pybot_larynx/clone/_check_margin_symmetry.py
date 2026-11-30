"""Check whether the two speakers' margins are structurally mirrored.

The scoring output has an exact symmetry that needs explaining before any verdict:
for bdl the margin is +0.14 and picks_own is 40/40, for rms the margin is -0.13 and
picks_own is 0/40. Those numbers are too tidy to be chance.

Suspect: for a given sentence the same two real recordings are compared, so
margin(bdl) and margin(rms) must sum to zero identically, because both renders are
being scored against the same pair {bdl_real, rms_real} of the same words. If the two
renders are also nearly identical to each other, then whichever pair member is closer
to the renders as a group wins for both — which would make "one speaker up, one down"
a property of the pair, not of either voice.

Check: (1) is margin(bdl) == -margin(rms) per sentence; (2) how far apart are the
bdl render and the rms render for the same sentence, compared with how far the real
recordings are from each other.
"""
from __future__ import annotations

import json

import numpy as np

from exp_20_pybot_larynx.clone import bilingual_id_common as C


def main():
    man = C.load_manifest()
    key = C.by_key(man)
    n = 200
    print("Per sentence: margin(bdl) + margin(rms), and render-to-render distance.\n")
    for branch in ("c0", "v10", "dense"):
        idx = json.loads((C.OUT / "renders" / branch / f"n{n}" / "index.json").read_text(encoding="utf8"))
        by = {}
        for rec in idx:
            by.setdefault(rec["sentence"], {})[rec["speaker"]] = C.REPO / rec["path"]

        sums, r_sep, real_sep = [], [], []
        for sid, pair in sorted(by.items()):
            if len(pair) < 2:
                continue
            b_real = C.read_wav_24k(C.REPO / key[("bdl", sid)]["path"])
            r_real = C.read_wav_24k(C.REPO / key[("rms", sid)]["path"])
            b_ren = C.read_wav_24k(pair["bdl"])
            r_ren = C.read_wav_24k(pair["rms"])
            mb = C.speaker_distance(b_ren, r_real) - C.speaker_distance(b_ren, b_real)
            mr = C.speaker_distance(r_ren, b_real) - C.speaker_distance(r_ren, r_real)
            sums.append(mb + mr)
            r_sep.append(C.speaker_distance(b_ren, r_ren))
            real_sep.append(C.speaker_distance(b_real, r_real))

        print(f"{branch:6s} margin(bdl)+margin(rms): median {np.median(sums):+.4f}  "
              f"|max| {np.max(np.abs(sums)):.4f}")
        print(f"{'':6s} render-to-render (bdl vs rms, same words): median {np.median(r_sep):.3f}")
        print(f"{'':6s} real-to-real   (bdl vs rms, same words): median {np.median(real_sep):.3f}")
        print(f"{'':6s} ratio render_sep / real_sep: {np.median(r_sep) / np.median(real_sep):.2f}x\n")

    print("Interpretation of the ratio above:")
    print("  ~0.0  -> the two readers produce the same voice; identity is not encoded at all")
    print("  ~1.0  -> the two renders are as far apart as the two real readers")
    print("  >1.0  -> the renders differ more than the readers do")


if __name__ == "__main__":
    main()
