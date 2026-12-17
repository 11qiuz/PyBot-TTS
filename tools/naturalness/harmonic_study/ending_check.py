"""Trace the last syllable in the W46 question without exporting a recorded waveform."""

from __future__ import annotations
from ..c0_dynamics.corpus import read
from ..c0_dynamics.public import pcm_hash
from . import study as st, mixture as m, skeleton as sk, recite


def audit():
    record = read(st.DOCS / "skeleton.json")
    if record["version"] != sk.tag():
        raise ValueError("Wrong diagnosis")
    r = next(r for r in st.panel() if r["uid"] == "welt_probe_03")
    info = st.utterance(r)
    a = m.setup(*info)
    guide = sk.teacher(r, a, info[0])
    lo, mid, hi = guide.spans[-1]
    rows = {}
    for arm in ("0000", "1100", "1110", "1111"):
        item = sk.version(a, guide, arm)
        y = sk.play(item)
        if [pcm_hash(y)] != record["pcm"][r["uid"]][arm]:
            raise ValueError("Different audio")
        rows[arm] = recite.final_word(y, item)
    data = dict(
        uid=r["uid"],
        word=a.words[-1]["hanzi"],
        reference_alignment_ms=int(5 * (hi - lo)),
        reference_aligned_vowel_ms=int(5 * (hi - mid)),
        references_voiced=int(guide.ref.voiced[mid:hi].sum()),
        generated=rows,
    )
    st.preserve(st.DOCS / "ending-check.json", data)
    return data


if __name__ == "__main__":
    print(audit())
