"""Create an offline paired listening panel from the calibrated DEV10 clips."""

from __future__ import annotations

import argparse
import base64
import hashlib
import itertools
import json
import random
from pathlib import Path

from .common import DEFAULT_OUT, SPEAKERS, TRAPS, load_manifest
from .replicate import groups_for

LABELS = {
    "CyberV4": "v4",
    "CyberV3": "v3",
    "CyberV2": "v2",
    "F5_Direct": "F5",
    TRAPS[1]: "v2 加粉红噪声与高通",
    "dev10_Converted": "第一次音色转换",
    "dev10_Motion": "Motion",
    "dev10_Timing": "Timing",
    "dev10_Joint": "Joint",
    "dev10_Light": "Light",
    "dev10_HalfMotion": "HalfMotion",
    "dev10_Rebuilt": "v4 同批重合成",
}
OPTIONS = ("Converted", "Timing", "Motion", "Joint", "Light", "HalfMotion")


def draw(mf, arm, seed):
    """Stratify across voices and counterbalance position for each primary comparison."""
    rng = random.Random(seed)
    comparisons = [
        ("CyberV4", "F5_Direct"),
        ("CyberV3", "CyberV4"),
        ("CyberV2", TRAPS[1]),
        ("dev10_Rebuilt", "dev10_" + arm),
    ]
    trials = []
    assignment = []
    for _ in comparisons:
        sides = [0, 0, 1, 1]
        rng.shuffle(sides)
        assignment.append(sides)
    for i, sp in enumerate(SPEAKERS):
        choices = [r for r in mf["CyberV4"] if r["sp"] == sp]
        for j, row in enumerate(rng.sample(choices, 4)):
            a, b = comparisons[j]
            if assignment[j][i]:
                a, b = b, a
            trials.append(dict(sp=sp, uid=row["uid"], prompt=row["text"], a=a, b=b, pair=j, repeat=None))
    rng.shuffle(trials)
    # Each comparison has a reversed duplicate. Space repeats away from their originals.
    # Pick a distinct voice per comparison. Minimize the last original's index.
    positions = {(r["pair"], r["sp"]): i for i, r in enumerate(trials)}
    candidates = [
        [positions[j, sp] for j, sp in enumerate(order)] for order in itertools.permutations(SPEAKERS)
    ]
    repeats = []
    for pos in min(candidates, key=max):
        r = trials[pos]
        repeats.append(dict(r, a=r["b"], b=r["a"], repeat=pos))
    rng.shuffle(repeats)
    return trials + repeats


def wav_data(path):
    # Browser playback uses plain mono PCM16. No resampling, normalizing or trimming here.
    import io
    import soundfile as sf

    y, sr = sf.read(path)
    dest = io.BytesIO()
    sf.write(dest, y, sr, format="WAV", subtype="PCM_16")
    return "data:audio/wav;base64," + base64.b64encode(dest.getvalue()).decode("ascii")


def build(out, output, arm, seed):
    mf = load_manifest(out)
    part = {
        "Converted": "stages_dev10.json",
        "Light": "followup_dev10.json",
        "HalfMotion": "half_dev10.json",
    }.get(arm, "trial_dev10.json")
    mf.update(groups_for(out, list(dict.fromkeys([part, "followup_dev10.json"]))))
    lookup = {(g, r["sp"], r["uid"]): r for g, rows in mf.items() for r in rows}
    refs = {
        sp: min((r for r in mf["Real_Ref"] if r["sp"] == sp), key=lambda r: abs(r["frames"] - 72000))
        for sp in SPEAKERS
    }
    bank, ids = [], {}

    def clip(row):
        if row["sha256"] not in ids:
            ids[row["sha256"]] = len(bank)
            bank.append(wav_data(out / row["wav"]))
        return ids[row["sha256"]]

    trials = draw(mf, arm, seed)
    for r in trials:
        for k in ("a", "b"):
            row = lookup[r[k], r["sp"], r["uid"]]
            if r["prompt"] != row["text"]:
                raise ValueError("Unpaired audio")
            r[k + "_clip"] = clip(row)
        r["ref_clip"] = clip(refs[r["sp"]])
    key = hashlib.sha256(json.dumps([trials, list(ids)]).encode()).hexdigest()[:16]
    payload = dict(version=1, id=key, trials=trials, labels=LABELS, bank=bank)
    template = Path(__file__).with_name("ballot.html").read_text(encoding="utf-8")
    content = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    if template.count("__PAYLOAD__") != 1:
        raise ValueError("Missing template")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(template.replace("__PAYLOAD__", content), encoding="utf-8")
    print("Listening panel", key, len(trials), "trials,", len(bank), "recordings")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--output", type=Path, default=DEFAULT_OUT / "listen.html")
    p.add_argument("--arm", choices=OPTIONS, default="HalfMotion")
    p.add_argument("--seed", type=int, default=20261214)
    a = p.parse_args()
    build(a.out, a.output, a.arm, a.seed)
