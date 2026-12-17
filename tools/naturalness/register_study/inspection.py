"""Descriptive diagnostics, enrollment plus open calibration material only."""

from __future__ import annotations
import argparse
import csv

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfiltfilt

from ..c0_dynamics.control import SR, analyse, clean, stream
from ..c0_dynamics.corpus import BANK, save, fingerprint
from ..c0_dynamics.public import examples
from ..c0_dynamics.render import speech
from ..cyber_r52.corpus import OUT
from . import corpus, source, meter
from .corpus import DOCS, VOICES


def broad(wave):
    # Separate calculation. No detector, pitch or voicing labels.
    x = np.asarray(wave, float)

    def energy(lo, hi):
        u = sosfiltfilt(butter(4, (lo, hi), fs=SR, btype="bandpass", output="sos"), x)
        return u**2

    p = energy(55, 190)
    q = energy(350, 2700)
    u = energy(55, 350)
    t = np.arange(0, len(x), meter.HOP)

    def smooth(z):
        a = np.cumsum(np.r_[0.0, z])
        return a[np.minimum(t + 600, len(z))] - a[np.maximum(0, t - 600)]

    total = meter.db(smooth(x * x))
    keep = total > np.percentile(total, 90) - 20
    return dict(
        entire=float(meter.db(p.sum()) - meter.db(q.sum())),
        whole_low=float(meter.db(u.sum()) - meter.db(q.sum())),
        active_low=float(np.median((meter.db(smooth(p)) - meter.db(smooth(q)))[keep])),
    )


def inspect(y):
    m = meter.observe(y)
    return dict(**m.summary(), **broad(y), sites=len(m.f)), m


def bass(c, db=4):
    # Fixed shelf control, deliberately independent of pitch and speaker.
    hz = np.fft.rfftfreq(1024, 1 / SR)
    t = 1.0 - np.clip((hz - 155.0) / 160.0, 0.0, 1.0)
    z = c.copy()
    z.log_env = np.array(c.log_env, dtype=float, copy=True)
    z.log_env[z.voiced] += db * (t * t * (3 - 2 * t)) * np.log(10.0) / 20.0
    return z


def lower(c):
    z = c.copy()
    z.f0_hz = c.f0_hz.copy()
    z.f0_hz[z.voiced] = np.maximum(62, z.f0_hz[z.voiced] * np.exp2(-2 / 12))
    return z


def text_controls(c, seed, full=True):
    u = source.prepare(c, seed)
    original = speech(c, seed)
    if not np.array_equal(source.render(u).normalized, original):
        raise ValueError("Not R5.2")
    out = dict(
        r52=original,
        pitch=speech(lower(c), seed),
        shelf=speech(bass(c), seed),
        bypass=source.render(u, hp=0, room_hp=0).normalized,
    )
    if full:
        out["no_voice_hp"] = source.render(u, hp=0).normalized
        out["no_room_hp"] = source.render(u, room_hp=0).normalized
    return out


def measure_case(r):
    if r["part"] not in ("enroll", "probe"):
        raise ValueError("No evaluation set during inspection")
    key = r["uid"]
    out = {}
    if r["text"]:
        c = corpus.load(r, True)
        out.update(text_controls(c, r["seed"], full=r["sp"] == "welt"))
    ref = corpus.reference(r)
    out["ref"] = ref
    if r["sp"] == "welt":
        a = analyse(ref)
        out["c0"] = speech(a, r["seed"])
        out["c0_bypass"] = source.render(source.prepare(a, r["seed"]), hp=0, room_hp=0).normalized
    result = []
    for k, y in out.items():
        values, _ = inspect(y)
        result.append(dict(sp=r["sp"], uid=key, part=r["part"], arm=k, **values))
    clean()
    return result


def dev(r):
    if r.sp not in VOICES:
        raise ValueError("Expected dev voice")
    path = OUT / "wavs" / (r.corpus + "_Calibrated") / (r.sp + "_" + r.uid + ".wav")
    if fingerprint(path) != r.digest:
        raise ValueError("Changed R52 PCM")
    y, rate = sf.read(path)
    if rate != SR:
        raise ValueError("Bad sample rate")
    return r.sp, meter.observe(y)


def collect(items, workers):
    obs = {s: [] for s in VOICES}
    for sp, z in stream(dev, items, workers):
        obs[sp].append(z)
    result = {}
    for s in VOICES:
        ref = [meter.observe(corpus.reference(r)) for r in corpus.rows("enroll", s)]
        result[s] = dict(enroll=meter.pooled(ref), dev=meter.pooled(obs[s]))
    return result


def coverage():
    out = {}
    for group in ("male", "bz"):
        root = BANK / group
        x = np.load(root / "frames.npy", allow_pickle=False, mmap_mode="r")
        f = x["pitch"].astype(float)
        hz = f[f > 0]
        row = dict(
            tag=group,
            frames=len(f),
            voiced=len(hz),
            hz=np.percentile(hz, [1, 5, 10, 25, 50, 75, 90]).tolist(),
            below={str(k): float(np.mean(hz < k)) for k in (85, 95, 100, 103, 110, 120, 130, 140)},
        )
        if group == "male":
            with np.load(root / "units.npz", allow_pickle=False) as data:
                tok = data["tokens"]
            by = {}
            for t in tok:
                a, b = int(t["start"]) + int(t["split"]), int(t["end"])
                good = (f[a:b] > 60) & (x["level"][a:b] > -44)
                yy = f[a:b][good]
                sp = str(int(t["uid"]) // 10000)
                stat = by.setdefault(
                    str(t["final"]), dict(total=0, low=0, sustained=0, sp=set(), v=0)
                )
                stat["total"] += 1
                stat["v"] += len(yy)
                if np.count_nonzero(yy < 110) >= 3:
                    stat["low"] += 1
                if len(yy) >= 6 and np.median(yy) < 110:
                    stat["sustained"] += 1
                    stat["sp"].add(sp)
            for t in by.values():
                t["sp"] = sorted(t["sp"])
            row["inventory"] = dict(
                tokens=len(tok),
                finals=len(by),
                low=sum(t["low"] for t in by.values()),
                sustained=sum(t["sustained"] for t in by.values()),
                zero=sum(t["sustained"] == 0 for t in by.values()),
                rare=sum(t["sustained"] < 5 for t in by.values()),
                details=by,
            )
        out[group] = row
    return out


def produce(workers):
    corpus.verify()
    groups = [r for r in corpus.rows() if r["part"] != "eval"]
    records = [v for trial in stream(measure_case, groups, workers) for v in trial]
    with (DOCS / "inspection.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    summary = dict(
        coverage=coverage(), pooled=collect([r for r in examples() if r.sp in VOICES], workers)
    )
    save(DOCS / "inspection.json", summary)
    print(len(groups), len(records), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=1)
    produce(p.parse_args().workers)
