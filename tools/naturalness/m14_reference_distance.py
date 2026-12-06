"""Audit distance to one recorded reading on the frozen NAT-01 panel."""

from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf

from exp_20_pybot_larynx import SR
from exp_20_pybot_larynx.clone.probe_arctic_text_calibration import mel_frames, score
from exp_20_pybot_larynx.clone.probe_paired_timbre import visible_wave

from .m14_probe import write_json
from .m14_ruler import DEFAULT_OUT, read_json


def active_audio(path: Path):
    x, sr = sf.read(path, dtype="float64")
    if sr != SR or x.ndim != 1 or not np.all(np.isfinite(x)) or not np.any(x):
        raise ValueError(f"Unexpected audio in {path}")
    return visible_wave(x)


def audit(root=DEFAULT_OUT):
    manifest = read_json(root / "manifest.json")
    rows = []
    systems = ("c0", "m12", "m14", "f5")
    for trial in manifest["trials"]:
        folder = root / "audio" / trial["key"]
        ref = mel_frames(active_audio(folder / "human.flac"), SR)
        distances = {s: score(ref, active_audio(folder / f"{s}.flac")) for s in systems}
        if not all(np.isfinite(x) for x in distances.values()):
            raise ValueError(trial["key"])
        rows.append({k: trial[k] for k in ("key", "speaker", "lang", "text")} | {"db": distances})
    if len(rows) != manifest["trial_count"] or len({r["key"] for r in rows}) != len(rows):
        raise ValueError("Incomplete or duplicated manifest")
    summary = {}
    for lang in sorted({r["lang"] for r in rows}):
        cases = [r for r in rows if r["lang"] == lang]
        comparison = Counter()
        for case in cases:
            delta = case["db"]["f5"] - case["db"]["m14"]
            comparison["tie" if abs(delta) <= 1e-8 else "f5" if delta < 0 else "m14"] += 1
        summary[lang] = {
            "recordings": len(cases), "distinct_texts": len({r["text"] for r in cases}),
            "mean_db": {s: float(np.mean([r["db"][s] for r in cases])) for s in systems},
            "closer_to_recorded_reading": {s: comparison[s] for s in ("f5", "m14", "tie")},
        }
    write_json(root / "reference_distance_audit.json", {
        "schema": "nat01-recorded-reading-distance-v1", "ruler_schema": manifest["schema"],
        "m14_weights_sha256": manifest["m14_weights_sha256"], "summary": summary, "rows": rows,
    })
    return summary


if __name__ == "__main__":
    print(audit(), flush=True)
