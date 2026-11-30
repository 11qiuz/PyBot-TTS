"""Tabulate the two-reader positive-control scores. Read-only reporting helper."""
from __future__ import annotations

import json
import statistics

from exp_20_pybot_larynx.clone import probe_two_speaker_positive_control as P

path = P.OUTPUT / "scores.json"
data = json.loads(path.read_text(encoding="utf8"))

print("rung        cells keys   v10   self  wrong  scram   gain_v10 gain_wrong  folds_won")
for key, row in data["summary"].items():
    db = row["mean_db"]
    print("%-11s %5.1f %4s  %.3f %.3f %.3f %.3f   %+.3f   %+.3f     %d/%d v10, %d/%d wrong, %d/%d scram, %d skipped"
          % (key, row["mean_cells"], "-", db["v10"], db["self"], db["wrong"], db["shuffled"],
             row["gain_vs_v10"], row["gain_vs_wrong"],
             row["fold_wins_v10"], row["folds"], row["fold_wins_wrong"], row["folds"],
             row["fold_wins_shuffled"], row["folds"], row["not_evaluable"]))
print()
for speaker in P.SPEAKERS:
    print("==", speaker)
    for key, row in data["summary"].items():
        ps = row["per_speaker"].get(speaker)
        if ps:
            print("  %-11s gain_vs_v10 %+.3f  gain_vs_wrong %+.3f  wins %d/%d  %d/%d"
                  % (key, ps["gain_vs_v10"], ps["gain_vs_wrong"],
                     ps["wins_v10"], ps["n"], ps["wins_wrong"], ps["n"]))
print()
for rung in P.LADDER:
    group = [f for f in data["folds"] if f["enroll"] == rung and f["evaluable"]]
    print("%2ds rung: matched keys median %.1f, held rime cells median %.1f, self keys median %.1f"
          % (rung, statistics.median([f["matched_keys"] for f in group]),
             statistics.median([f["cells"] for f in group]),
             statistics.median([f["self_keys"] for f in group])))
