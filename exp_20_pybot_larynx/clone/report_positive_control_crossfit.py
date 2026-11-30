"""Recount the crossfit claim in the written record. Read-only."""
from __future__ import annotations

import json
from collections import Counter

import numpy as np

from exp_20_pybot_larynx.clone import probe_two_speaker_positive_control as P

data = json.loads((P.OUTPUT / "crossfit.json").read_text(encoding="utf8"))
rows = list(data.values())
positive = [r for r in rows if r["gain_self_over_donor"] > 0]
excluded = [r for r in rows if r["ci_low"] > 0]
print("folds", len(rows))
print("gain positive", len(positive), "of", len(rows))
print("CI above zero", len(excluded), "of", len(rows))
print("median gain %.4f" % float(np.median([r["gain_self_over_donor"] for r in rows])))
print("mean gain %.4f" % float(np.mean([r["gain_self_over_donor"] for r in rows])))
print("mean cells %.1f" % float(np.mean([r["cells"] for r in rows])))
print("mean shared keys %.1f" % float(np.mean([r["shared_keys"] for r in rows])))
print("mean self-better frac %.3f" % float(np.mean([r["self_better_frac"] for r in rows])))
by_target = Counter(k.split("/")[0] for k in data)
print("folds by target", dict(by_target))
for target in sorted({k.split("/")[0] for k in data}):
    sub = [v for k, v in data.items() if k.startswith(target)]
    print(" ", target, "gain median %+.4f" % float(np.median([r["gain_self_over_donor"] for r in sub])),
          "CI>0", sum(r["ci_low"] > 0 for r in sub), "/", len(sub))
print("mean rms self %.4f donor %.4f v10 %.4f" % (
    float(np.mean([r["rms_self"] for r in rows])),
    float(np.mean([r["rms_donor"] for r in rows])),
    float(np.mean([r["rms_v10"] for r in rows]))))
