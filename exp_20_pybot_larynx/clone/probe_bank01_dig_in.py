"""Measure the phrase identified in BANK-01 using the PCM from the listening page."""

import base64
import json
import re
from itertools import groupby

import numpy as np

from exp_20_pybot_larynx import HOP, SR
from exp_20_pybot_larynx.clone.build_audible_bank_listen import PAGE, SAME, rms_row, trials
from exp_20_pybot_larynx.clone.probe_audible_bank_residual import MATCHED, SAMPLES
from exp_20_pybot_larynx.clone.probe_timbre_coupling_matched import (
    PhoneCapture, load_json, mel_contour, paired_rms, synthesize, write_json,
)
from exp_20_pybot_larynx.crossling.en_frontend_v2 import plan_en_v2


def measure():
    source = PAGE.read_text(encoding="utf8")
    embedded = re.search(r'<script type="application/json" id="sounds">(.*?)</script>', source)
    groups = json.loads(embedded.group(1))
    row = next(r for r in load_json(MATCHED / "results.json")["rows"] if r["sentence"] == SAME)
    studio = PhoneCapture()
    synthesize(row["text"], "bdl", studio=studio)
    phones = plan_en_v2(row["text"])["phones"]
    assert [p["ipa"] for p in phones] == [s.phone for s in studio.spans]
    words = []
    for _, token in groupby(zip(phones, studio.spans), key=lambda p: p[0]["word_idx"]):
        items = list(token)
        words.append((items[0][0]["word"], items[0][1].start, items[-1][1].end))
    assert [w.lower() for w, _, _ in words[:2]] == ["dig", "in"]

    control = studio.control
    regions = {}
    for name, group in (("dig_in", words[:2]), ("remaining_words", words[2:])):
        region = np.zeros(len(control.voiced), dtype=bool)
        for _, lo, hi in group:
            region[lo:hi] = True
        regions[name] = region & control.voiced
    rows = {}
    for group, (sid, a, b, _) in zip(groups[:2], trials(rms_row()["sentence"])[:2], strict=True):
        assert sid == SAME and a.split("_", 1)[0] == b.split("_", 1)[0]
        waves = [np.frombuffer(base64.b64decode(p), dtype="<i2") / 32768.0 for p in group["pcm"]]
        assert all(len(w) == len(studio.clip.samples) for w in waves)
        shapes = [mel_contour(w, control, np.ones(len(control.voiced), dtype=bool)) for w in waves]
        rows[a.split("_", 1)[0]] = {
            name: paired_rms(shapes[0][mask], shapes[1][mask]) for name, mask in regions.items()
        }
    return {
        "sentence": SAME,
        "phrase": "Dig in",
        "seconds": [words[0][1] * HOP / SR, words[1][2] * HOP / SR],
        "voiced_frames": {k: int(mask.sum()) for k, mask in regions.items()},
        "centered_mel_shape_difference_db": rows,
        "method": "BANK-01 page PCM, fixed BDL voice controls, same-clock voiced frames inside word spans. "
                  "Frame-centered shape in the first 30 Mel bands, RMS over bands and frames. "
                  "Selections describe the difference in the sound; salience is a separate listener judgment.",
    }


if __name__ == "__main__":
    path = SAMPLES / "bank01_feedback" / "dig_in.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    result = measure()
    write_json(path, result)
    print(json.dumps(result, indent=2))
