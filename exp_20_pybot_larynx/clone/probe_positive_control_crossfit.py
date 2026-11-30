"""Do the two readers' corrections differ from each other, or only from V10?

The ladder says a real correction beats a meaningless one. It does not yet say one
reader's correction beats the other's. That is the question the three-clip study
depends on, so it is asked here at the largest enrollment: fit speaker A's correction,
apply it to speaker B's held sentences and vice versa, and compare with B's own
correction on the same held rimes. A paired bootstrap over held rimes gives the
interval, which the earlier single-point claim did not have.

    python -m exp_20_pybot_larynx.clone.probe_positive_control_crossfit
"""
from __future__ import annotations

import json

import numpy as np

from exp_20_pybot_larynx.clone import probe_two_speaker_positive_control as P
from exp_20_pybot_larynx.clone import probe_two_speaker_positive_eval as E

RUNG = 12
BOOT = 4000


def run():
    data = E.load_cache()
    need = {s: E.keys_of(data[s], sorted(data[s])) for s in P.SPEAKERS}
    out = {}
    for seed in range(P.REPEATS):
        picked = {s: E.pick(data[s], RUNG, mode="random", seed=seed, need=need[s]) for s in P.SPEAKERS}
        tables = {s: E.fit([t for i in picked[s] for t in data[s][i]["tokens"]]) for s in P.SPEAKERS}
        for target in P.SPEAKERS:
            donor = [s for s in P.SPEAKERS if s != target][0]
            held = [i for i in sorted(data[target]) if i not in picked[target]]
            tokens = [t for i in held for t in data[target][i]["tokens"]]
            shared = set(tables[target]) & set(tables[donor])
            cells = [t for t in tokens if (t["final"], t["tone"]) in shared]
            if not cells:
                continue
            self_err = np.array([np.mean((t["real"] - (t["v10"] + tables[target][(t["final"], t["tone"])])) ** 2)
                                 for t in cells])
            donor_err = np.array([np.mean((t["real"] - (t["v10"] + tables[donor][(t["final"], t["tone"])])) ** 2)
                                  for t in cells])
            v10_err = np.array([np.mean((t["real"] - t["v10"]) ** 2) for t in cells])
            diff = np.sqrt(donor_err) - np.sqrt(self_err)
            rng = np.random.default_rng(seed)
            boot = np.array([np.mean(diff[rng.integers(0, len(diff), len(diff))]) for _ in range(BOOT)])
            key = f"{target}_vs_{donor}/{seed}"
            out[key] = dict(
                cells=int(len(cells)), shared_keys=int(len(shared)),
                rms_self=float(np.sqrt(np.mean(self_err))), rms_donor=float(np.sqrt(np.mean(donor_err))),
                rms_v10=float(np.sqrt(np.mean(v10_err))),
                gain_self_over_donor=float(np.mean(diff)),
                ci_low=float(np.percentile(boot, 2.5)), ci_high=float(np.percentile(boot, 97.5)),
                self_better_frac=float(np.mean(diff > 0)))
            row = out[key]
            print("%s cells=%d gain=%.3f CI=[%.3f, %.3f] self<donor %.0f%%"
                  % (key, row["cells"], row["gain_self_over_donor"], row["ci_low"], row["ci_high"],
                     100 * row["self_better_frac"]), flush=True)
    (P.OUTPUT / "crossfit.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf8")
    return out


if __name__ == "__main__":
    run()
