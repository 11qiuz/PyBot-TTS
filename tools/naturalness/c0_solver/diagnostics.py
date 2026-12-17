"""Post-plan descriptions. No supplementary significance tests or tuning."""

from __future__ import annotations
import argparse
import csv
from io import StringIO

import numpy as np

from ..c0_dynamics.corpus import SPEAKERS
from .corpus import DOCS
from .study import PLANTED, REAL


def read_panel(path):
    out = {}
    with path.open(encoding="utf8", newline="") as f:
        for r in csv.DictReader(f):
            sp, uid, key = (r.pop(k) for k in ("speaker", "uid", "arm"))
            if r.pop("corpus") != "follow":
                raise ValueError("Unexpected group")
            if (sp, uid, key) in out:
                raise ValueError("Duplicate observation")
            out[sp, uid, key] = {k: float(v) for k, v in r.items()}
    return out


def tie(witness, fit):
    """Only compares these two fixed candidate solutions, with no reoptimization."""
    data = fit["loss"] ** 2 - witness["loss"] ** 2
    overall = fit["regular"] ** 2 - witness["regular"] ** 2
    saved = data - overall
    at = data / saved if saved > 0 and data > 0 else None
    if at is not None:
        if (0.0 < at < 1.0) != (overall < 0.0) and abs(overall) > 1.0e-11:
            raise ValueError("Invalid two-candidate crossing point")
        if not np.isclose(data - at * saved, 0.0, atol=1.0e-12):
            raise ValueError("Crossing point does not give a tie")
    return dict(
        data_increase=data, penalty_saved=saved, total_change=overall, critical_multiplier=at
    )


def deletion(speaker_diffs):
    x = np.array(speaker_diffs)
    if x.shape != (6, 12) or not np.isfinite(x).all():
        raise ValueError("Need 12 paired values per speaker")
    means = x.mean(axis=1)
    kept = np.array([np.delete(x, j, axis=0).mean() for j in range(6)])
    if abs(kept.mean() - x.mean()) > 1.0e-10:
        raise ValueError("Unbalanced speaker deletion")
    return dict(
        mean=float(x.mean()),
        median=float(np.median(x)),
        negative=int((x < 0).sum()),
        zero=int((x == 0).sum()),
        positive=int((x > 0).sum()),
        lower_speakers=int((means < 0).sum()),
        omit_one_low=float(kept.min()),
        omit_one_high=float(kept.max()),
        **dict(zip(SPEAKERS, means.tolist(), strict=True)),
    )


def analyze():
    comparisons = []
    preference = []
    for name, main in (("positive", PLANTED), ("real", REAL)):
        values = read_panel(DOCS / (name + ".csv"))
        lookup = {s: sorted({uid for sp, uid, _ in values if sp == s}) for s in SPEAKERS}
        if name == "positive":
            for s, uids in lookup.items():
                for uid in uids:
                    witness = values[s, uid, "witness"]
                    for arm in ("same_plain22", "same_plain66", "same_free66"):
                        z = tie(witness, values[s, uid, arm])
                        preference.append(dict(speaker=s, uid=uid, arm=arm, **z))
        for a, b, k in main:
            deltas = [
                [values[s, uid, a][k] - values[s, uid, b][k] for uid in lookup[s]] for s in SPEAKERS
            ]
            comparisons.append(dict(panel=name, left=a, right=b, metric=k, **deletion(deltas)))
    if len(comparisons) != 28 or len(preference) != 216:
        raise ValueError("Incomplete contrasts")
    return {"sensitivity": comparisons, "tradeoff": preference}


def validate(check=True):
    paths = []
    for key, items in analyze().items():
        f = StringIO(newline="")
        out = csv.DictWriter(f, fieldnames=list(items[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(items)
        body = f.getvalue().encode("utf8")
        path = DOCS / (key + ".csv")
        if not check and not path.exists():
            path.write_bytes(body)
        if path.read_bytes() != body:
            raise ValueError("Post-plan report mismatch " + key)
        paths.append(path)
    return paths


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    print(validate(p.parse_args().check))
