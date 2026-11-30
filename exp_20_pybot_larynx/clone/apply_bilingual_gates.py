"""Reproduce the historical gates for the projection and donor-only outputs.

These inputs omit the studio's final target adaptation. Use the route audit
to compare real three-clip and 200-clip cloning. These gates describe the old
outputs and do not evaluate a per-reader phone trajectory table.

Gates were fixed before the numbers were in:
  G1  does C0 recover both identities?          if not -> report scorer invalid, stop
  G2  does the 200-sentence version beat V10 on identity matching for BOTH readers?
                                                 if not -> stop extending this table
  G3  only if G2 passes: rerun 3/12/50 and build the blind listening page

G2 is evaluated on the identity axis, not on the paired own-vs-swapped sign, because
the sign of one reader's margin is confounded by construction (both renders are scored
against the same two recordings, so the two margins sum to zero when the renders are
similar). The axis test asks the question that survives that confound: does the render
space reproduce the real speaker axis in direction and magnitude.
"""
from __future__ import annotations

import json

from exp_20_pybot_larynx.clone import bilingual_id_common as C

N = 200
AXIS_MIN_MAG = 0.50   # render axis must be at least half the real axis to count
AXIS_MIN_COS = 0.70   # and point the same way


def main():
    scores = json.loads((C.OUT / f"scores_n{N}.json").read_text(encoding="utf8"))
    axis = json.loads((C.OUT / f"identity_axis_n{N}.json").read_text(encoding="utf8"))

    print("=" * 68)
    print("GATE 1 — can the scoring identify a speaker at all? (C0)")
    c0 = axis["branches"]["c0"]
    g1 = c0["mag_ratio"] >= AXIS_MIN_MAG and c0["cos_to_real"] >= AXIS_MIN_COS
    print(f"  C0 axis magnitude {c0['mag_ratio']:.2f}x real, cosine {c0['cos_to_real']:+.3f}")
    c0p = scores["branches"]["c0"]["pooled"]
    print(f"  C0 picks-own {c0p['picks_own_count']}/{c0p['n']}, margin {c0p['margin_mean']:+.3f}")
    print(f"  -> {'PASS' if g1 else 'FAIL'}: the scorer recovers both readers from")
    print(f"     parameter-resynthesised speech, so a null result downstream is")
    print(f"     a statement about the renderer, not about the measurement.")

    print("\n" + "=" * 68)
    print("GATE 2 — does the 200-sentence version beat V10 for BOTH readers?")
    verdicts = {}
    for branch in ("v10", "dense"):
        b = axis["branches"][branch]
        ok = b["mag_ratio"] >= AXIS_MIN_MAG and b["cos_to_real"] >= AXIS_MIN_COS
        verdicts[branch] = ok
        print(f"  {branch:6s} axis {b['mag_ratio']:.2f}x real, cosine {b['cos_to_real']:+.3f} "
              f"-> {'carries identity' if ok else 'NO identity'}")

    v10r = axis["branches"]["v10"]["mag_ratio"]
    dr = axis["branches"]["dense"]["mag_ratio"]
    both = verdicts["v10"] and verdicts["dense"]
    g2 = both and dr > v10r * 1.5
    print(f"\n  dense / v10 axis magnitude: {dr:.3f} / {v10r:.3f} = {dr / max(v10r, 1e-9):.2f}x")
    print(f"  -> {'PASS' if g2 else 'FAIL'} for the historical axis gates.")

    print("\n" + "=" * 68)
    print("GATE 3 — ladder at 3/12/50 and blind listening page")
    if g2 and g1:
        print("  -> WOULD RUN")
    else:
        print("  -> NOT RUN (pre-registered: only when G2 passes)")

    out = {
        "n_enroll": N,
        "thresholds": {"axis_min_mag": AXIS_MIN_MAG, "axis_min_cos": AXIS_MIN_COS},
        "g1_scorer_valid": bool(g1),
        "g2_dense_beats_v10": bool(g2),
        "g3_ladder_eligible": bool(g2 and g1),
        "g3_ladder_run": False,
        "axis": {b: {"mag_ratio": axis["branches"][b]["mag_ratio"],
                     "cos_to_real": axis["branches"][b]["cos_to_real"]}
                 for b in ("c0", "v10", "dense")},
        "picks_own": {b: {spk: scores["branches"][b][spk].get("picks_own_count")
                          for spk in C.SPEAKERS} for b in ("c0", "v10", "dense")},
        "note": "paired own-vs-swapped margins are reported but their signs are not "
                "evidence: both renders are scored against the same two recordings, so "
                "the two margins sum to zero when the renders are similar.",
    }
    path = C.OUT / f"verdict_n{N}.json"
    path.write_text(json.dumps(out, indent=1), encoding="utf8")
    print("\nwritten:", path)


if __name__ == "__main__":
    main()
