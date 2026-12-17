"""DEV60 check of vowel interiors versus cross-syllable transitions.

Scores are pooled over frames in the original BZNSYP register. No DEV audio
enters synthesis. The reference uses only DEV controls and annotation spans.
"""

from __future__ import annotations
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d, minimum_filter1d
from ..zh_p9_trajectory import Utterance, controls, decode
from ..zh_p9_trajectory_audit import dev_texts
from ..zh_p9_trajectory_cadence import Cadence
from ..zh_p9_trajectory_index import pack, unpack
from ..zh_p9_trajectory_match import FREQ, BAND, DB, interp, rms_db, shape
from ..zh_p9_trajectory_voice import _DEFAULT
from .articulation import RimePath, Selection, articulate
from .audit import transitions
from .features import kind
from .motion import pitch, effort, relieve
from .voice import Planner


@dataclass(frozen=True)
class Policy(Selection):
    lock: bool = False
    restricted: bool = False


def alternatives():
    return {
        "free": Policy(),
        "restricted": Policy(restricted=True, seam=1.43, neighbor=2.3),
        "locked": Policy(lock=True),
    }


class Comparison(RimePath):
    def middle(self, head, tail, w, p):
        a = head.ids
        b = tail.ids
        same = a[:, None] == b[None, :]
        if p.lock:
            cost = np.where(same, -p.contiguous, np.inf)
            return cost, np.zeros_like(cost), np.zeros_like(cost)
        cost, x, y = super().middle(head, tail, w, p)
        if p.restricted:
            n = (w["duration_ms"] - w["onset_ms"]) / 5
            risk = (0.76 if n < 18 else 0.0) + (0.63 if w["tone"] == 3 else 0.0)
            risk += 0.63 * ((self.t["voiced"][a, None] < 0.78) | (self.t["voiced"][b][None, :] < 0.78))
            cost += ~same * (0.94 + 1.33 * risk + 0.23 * 1.33 * np.maximum(0.0, cost - 4.4))
        return cost, x, y

    def edge(self, a, b, first, nxt, p):
        score = super().edge(a, b, first, nxt, p)
        if p.restricted and kind(nxt["onset"]) > 1:
            return np.where(score > 0.0, 0.52 * score, score)
        return score


def observe(u, fields):
    """RMS of the spectral difference between two frames 20 ms apart."""
    c = u.control
    db = rms_db(c.log_env)
    x = shape(interp(c.log_env, FREQ, BAND))
    x = gaussian_filter1d(x, 0.85, axis=1)[:, 5:68] / DB
    active = minimum_filter1d(c.voiced & (db > -39.0), 5, mode="constant", cval=0)
    regions = {"edge": np.zeros_like(active), "middle": np.zeros_like(active), "cut": np.zeros_like(active)}
    for j, ((start, s, r), w) in enumerate(zip(u.spans, u.units, strict=True)):
        if j and u.spans[j - 1][2] + 2 >= start:
            regions["edge"][max(start - 4, 0) : start + 5] = True
        n = (r - s) // 4
        regions["middle"][s + n : r - n] = True
        i = w.get("cut_frame")
        if i is not None:
            regions["cut"][max(i - 2, 0) : i + 3] = True
    period = 12.0 * np.log2(np.maximum(c.f0_hz, 55.0))

    def delta(y):
        return np.roll(y, 2, axis=0) - np.roll(y, -2, axis=0)

    metrics = {
        "spectrum_db": np.sqrt(np.mean(delta(x) ** 2, 1)),
        "pitch_st": abs(delta(period)),
        "intensity_db": abs(delta(db)),
    }
    for name, mask in regions.items():
        for key, y in metrics.items():
            fields[name + "_" + key].extend(y[active & mask].tolist())


def reference(uid, index, allowed):
    from ..zh_p9_trajectory_bank import AUDIO, extract

    if uid not in allowed:
        raise ValueError("Unexpected reference outside DEV")
    n = index["train_utt_metas"][uid]["n_syllables"]
    by = index["by_utt_syl"]
    rows = [index["tokens"][by[uid, i]] for i in range(n) if (uid, i) in by]
    spans = [(a.start_fr, a.start_fr + a.split_fr, a.end_fr) for a in rows]
    x = unpack(pack(extract(AUDIO / (uid + ".wav")))).astype(float)
    return Utterance([{} for _ in rows], None, spans, decode(x))


def compare(p, g, words, opt):
    u = articulate(g, [x.copy() for x in words], p=opt)
    pitch(p.arcs, u, p.contour)
    effort(u, p.arcs)
    relieve(u.control, u, p.arcs)
    return u


def batch(rows):
    from exp_20_pybot_larynx.acoustics.knowledge import get_splits, load_v15_index_cached

    allowed = set(get_splits()[1])
    index = load_v15_index_cached()
    p = Planner.load()
    g = Comparison(p.voice)
    count = defaultdict(Counter)
    results = defaultdict(lambda: defaultdict(list))
    for uid, text in rows:
        words = p.phrasing.plan(text)
        p.arcs.plan(words, p.contour)
        utterances = {"phase4": controls(p.voice, text, _DEFAULT, cadence=Cadence(1.0, 1.0))}
        for name, opt in alternatives().items():
            utterances[name] = compare(p, g, words, opt)
        for name, u in utterances.items():
            observe(u, results[name])
            transitions(p.voice, u, count[name])
        observe(reference(uid, index, allowed), results["reference"])
    return {k: dict(v) for k, v in results.items()}, dict(count)


def summary(values):
    return {
        key: dict(n=len(x), mean=round(float(np.mean(x)), 4), p95=round(float(np.percentile(x, 95)), 4))
        for key, x in values.items()
        if len(x)
    }


def audit(workers=1):
    rows = dev_texts()
    results = defaultdict(lambda: defaultdict(list))
    counts = defaultdict(Counter)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for obj, count in pool.map(batch, [rows[i::workers] for i in range(workers)]):
            for name, fields in obj.items():
                for key, x in fields.items():
                    results[name][key].extend(x)
            for name, v in count.items():
                counts[name].update(v)
    return {"sentences": len(rows), "paths": counts, "frames": {k: summary(v) for k, v in results.items()}}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--workers", type=int, choices=range(1, 9), default=2)
    args = cli.parse_args()
    if args.output.exists():
        cli.error("Use a new JSON path")
    obj = audit(args.workers)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf8") as f:
        json.dump(obj, f, indent=2)
    print(json.dumps(obj["paths"]))
