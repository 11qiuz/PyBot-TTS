"""Recompute the edit counts from saved transcriptions in the offline judge environment."""

import json
import sys


def verify_edits(row):
    from tools.naturalness.zh_nat_p6_bank import normalize_zh_cer_text as normalized
    from tools.judge.judge_cli import _edit_distance

    text = normalized(row["text"])
    prediction = normalized(row["prediction"])
    edits = _edit_distance(text, prediction)
    if not text or (len(text), edits) != (row["n"], row["edits"]):
        raise ValueError(f"Invalid edit count for {row['uid']}")
    return "".join(text), "".join(prediction)


if __name__ == "__main__":
    records = [verify_edits(r) for r in json.load(sys.stdin)]
    print(json.dumps(records))
