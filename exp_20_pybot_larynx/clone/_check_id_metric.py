"""Check the identity metric behaves before trusting it on renders.

Three properties are required for the metric to mean anything:
  1. a recording matches itself far better than it matches the other reader;
  2. rereading the same words twice (a real vs real pair across readers) is a fair
     lower bound, so a render can be placed on that scale;
  3. the number is stable under level changes, because level is not identity.
"""
from __future__ import annotations

import numpy as np

from exp_20_pybot_larynx.clone import bilingual_id_common as C


def main():
    man = C.load_manifest()
    key = C.by_key(man)
    test = [it["sentence"] for it in C.items(man, "bdl", "test") if it["sentence"] in
            {x["sentence"] for x in C.items(man, "rms", "test")}]
    print(f"paired test sentences: {len(test)}")

    same, cross = [], []
    for sid in test[:12]:
        a = C.read_wav_24k(key[("bdl", sid)]["path"])
        b = C.read_wav_24k(key[("rms", sid)]["path"])
        same.append(C.speaker_distance(a, a))
        cross.append(C.speaker_distance(a, b))
        # level invariance: scale by 0.5 (about -6 dB)
        same.append(C.speaker_distance(a, a * 0.5))
    same = np.array(same)
    cross = np.array(cross)
    print(f"self distance  : median {np.median(same):.3f}  max {same.max():.6f}")
    print(f"bdl vs rms real: median {np.median(cross):.3f}  min {cross.min():.3f}")
    ratio = np.median(cross) / 1e-3
    print(f"cross/self (self clipped to 1e-3): {ratio:.0f}x")
    scale_only = [C.speaker_distance(a, a * 0.5) for a in
                  [C.read_wav_24k(key[("bdl", s)]["path"]) for s in test[:4]]]
    print("level invariant (scaled copy):", bool(np.all(np.array(scale_only) < 1e-6)),
          f"max {max(scale_only):.2e}")

    # A real recording must be closer to its own reader than to the other one.
    own_wins = 0
    for sid in test[:12]:
        a = C.read_wav_24k(key[("bdl", sid)]["path"])
        b = C.read_wav_24k(key[("rms", sid)]["path"])
        # split each recording in half and ask the halves to identify the reader
        h = len(a) // 2
        d_a = C.speaker_distance(a[:h], a)
        d_b = C.speaker_distance(a[:h], b)
        own_wins += int(d_a < d_b)
    print(f"C0-style sanity (bdl half vs full): own closer in {own_wins}/12")


if __name__ == "__main__":
    main()
