"""Rule out the boring explanation: maybe the donor transport never ran.

A magnitude ratio of 0.01x is so flat that the first thing to check is whether the
`dense` branch differs from V10 at all at the code level, i.e. whether
`apply_en_donor_transport` was actually reached and whether the English donor basis
exists on this machine. If the basis is missing, `clone_target_profile` is silently
ignored and `dense` IS V10 with different post-processing — a plumbing fact, not a
finding about the method.

Also reports how much the two readers' profiles actually differ, so that "identical
renders" cannot be explained by "identical profiles".
"""
from __future__ import annotations

import json

import numpy as np

from exp_20_pybot_larynx.clone import bilingual_id_common as C


def main():
    print("1) Is the English donor basis available on this machine?")
    from exp_20_pybot_larynx.crossling.en_donor_eigenvoice import (
        EN_DONOR_BASIS_PATH,
        get_en_donor_basis,
        is_en_donor_basis_ready,
    )
    print(f"   path: {EN_DONOR_BASIS_PATH}")
    print(f"   exists: {EN_DONOR_BASIS_PATH.exists()}  ready: {is_en_donor_basis_ready()}")
    basis = get_en_donor_basis()
    print(f"   loaded basis: {type(basis).__name__ if basis is not None else None}")
    if basis is not None:
        attrs = [a for a in dir(basis) if not a.startswith("_")]
        print(f"   basis attrs: {attrs[:12]}")

    print("\n2) Do the two 200-sentence profiles differ at all?")
    from exp_20_pybot_larynx.clone.render_bilingual_id import build_profile
    vecs = {}
    for spk in C.SPEAKERS:
        prof = build_profile(spk, 200)
        d = prof.to_dict()
        flat = []
        for k, v in d.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                flat.append(float(v))
            elif isinstance(v, list) and v and isinstance(v[0], (int, float)):
                flat.extend(float(x) for x in v)
            elif isinstance(v, str) and len(v) > 64:
                flat.append(float(len(v)))
        vecs[spk] = np.array(flat, dtype=float)
        print(f"   {spk}: {len(flat)} scalar fields, "
              f"profile_id={d.get('profile_id')}, name={d.get('name')}")

    a, b = vecs["bdl"], vecs["rms"]
    if len(a) == len(b) and len(a):
        denom = (np.linalg.norm(a) + np.linalg.norm(b) + 1e-12)
        print(f"   relative distance between profiles: "
              f"{np.linalg.norm(a - b) / denom:.4f}")
    else:
        print(f"   field count differs ({len(a)} vs {len(b)}), compare by shared keys")
        da = {k: v for k, v in json.loads((C.OUT / 'profiles' / 'bdl_n200.json')
                                          .read_text(encoding='utf8')).items()
              if isinstance(v, (int, float))}
        db = {k: v for k, v in json.loads((C.OUT / 'profiles' / 'rms_n200.json')
                                          .read_text(encoding='utf8')).items()
              if isinstance(v, (int, float))}
        shared = sorted(set(da) & set(db))
        print(f"   shared scalar keys: {len(shared)}")
        for k in shared[:20]:
            rel = abs(da[k] - db[k]) / (abs(da[k]) + abs(db[k]) + 1e-12)
            print(f"     {k:38s} bdl={da[k]:+.4f} rms={db[k]:+.4f} rel={rel:.4f}")

    print("\n3) Did `dense` reach the donor transport code path?")
    import inspect
    from exp_20_pybot_larynx.crossling import en_stage10_renderer as R
    src = inspect.getsource(R.build_stage10_en_control)
    gate = [ln.strip() for ln in src.splitlines()
            if "clone_target_profile is not None" in ln or "get_en_donor_basis" in ln]
    print("   gate lines:")
    for g in gate:
        print(f"     {g}")
    print("   NOTE: the gate requires project_to_zh_speaker=False AND a cloned profile.")
    print("         dense passes both; v10 passes neither.")


if __name__ == "__main__":
    main()
