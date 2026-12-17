"""Sensitivity and sham corrections on the immutable R5.2 development waveforms."""

from __future__ import annotations
import argparse
from functools import lru_cache
import csv
import time
import numpy as np

from .control import stream, select
from .coordinates import levels
from .corpus import CACHE, DOCS, save, read
from .features import Atlas, observation, read_row
from .lesion import lesion
from .public import examples, pcm_hash, load_public
from .recovery import (
    fixed,
    blind,
    rotate,
    global_probe,
    DELAYS,
    score,
    rms,
    verify as verify_timing,
)
from .render import speech
from .study_lock import lock

ROOT = CACHE / "transfer"


def verify(record=False):
    verify_timing()
    return lock(
        "transfer",
        ("public", "transfer"),
        extra=(DOCS / "restore-lock.json",),
        record=record,
        started=ROOT.exists(),
    )


@lru_cache(maxsize=1)
def fit_atlas():
    return Atlas([read_row(r)[0] for r in select(["fit"])])


def one(job):
    row, version = job
    dest = ROOT / (row.path.stem + ".json")
    if dest.is_file():
        z = read(dest)
        if z["version"] != version or z["digest"] != row.digest:
            raise ValueError("R5.2 changed")
        return z
    speaker = "BZ" if row.sp == "studio" else "transfer"
    c = load_public(row)
    original = speech(c, row.seed)
    if pcm_hash(original) != row.digest:
        raise ValueError("R5.2 mismatch")
    v = c.voiced
    x = levels(c.log_env)
    lag = global_probe(x, speaker)
    k = blind(x, v, speaker)
    kr = blind(rotate(x), v, speaker)
    ref = observation(original, c, start=0)
    atlas = fit_atlas()
    base = atlas.score(ref)[v].mean()
    m = dict(
        global_ms=float(lag[8, 0] * 5),
        global_abs=abs(float(lag[8, 0] * 5)),
        global_exact=float((lag[:, 0] + DELAYS == 0).mean()),
        rotate_exact=float((lag[:, 1] + DELAYS == 0).mean()),
        global_large=float(abs(lag[8, 0]) >= 2),
        lag_ms=rms(k[v]) * 5,
        changed=float((abs(k[v]) > 0.2).mean()),
    )
    for name, offset in (("blind", k), ("opposite", -k), ("rotated", kr)):
        if not np.any(offset):
            m[name + "_distance"] = m[name + "_audio"] = 0.0
            continue
        trial = fixed(c, offset)
        y = observation(speech(trial, row.seed), trial, start=0)
        m[name + "_distance"] = float(atlas.score(y)[v].mean() - base)
        m[name + "_audio"] = score(ref, y, v)["audio"]
    m["contrast"] = m["blind_distance"] - m["opposite_distance"]
    # The unadjusted edition is the target ONLY for deliberately added offsets.
    inj = lesion(c, row.seed + 40285)
    guess = blind(levels(inj.broken.log_env), v, speaker)
    target = observation(speech(inj.clean, row.seed), inj.clean, start=0)
    for key, z in (("broken", inj.broken), ("repair", fixed(inj.broken, guess))):
        y = observation(speech(z, row.seed), z, start=0)
        m[key] = score(target, y, v)["audio"]
        m[key + "_distance"] = float((atlas.score(y) - atlas.score(target))[v].mean())
    m["gain"] = m["repair"] - m["broken"]
    m["injected_distance"] = m["repair_distance"] - m["broken_distance"]
    data = dict(
        sp=row.sp,
        uid=row.uid,
        corpus=row.corpus,
        version=version,
        digest=row.digest,
        metrics=m,
        sweeps=lag.tolist(),
    )
    save(dest, data)
    return data


def report(rows, version):
    names = list(rows[0]["metrics"])
    voices = sorted({r["sp"] for r in rows})
    prompts = sorted({(r["corpus"], r["uid"]) for r in rows})
    if len(voices) != 5 or len(prompts) != 22 or len(rows) != 110:
        raise ValueError("Unbalanced panel")
    values = {(r["corpus"], r["uid"], r["sp"]): [r["metrics"][k] for k in names] for r in rows}
    data = np.array([[values[f, i, s] for s in voices] for f, i in prompts])
    if not np.isfinite(data).all():
        raise ValueError("Non-finite")
    rng = np.random.default_rng(19271)
    # Resample text within each source. The five fixed voices stay together.
    weights = (
        np.column_stack([rng.multinomial(n, np.ones(n) / n, size=10000) for n in (10, 12)]) / 22
    )
    groups = {}
    for label, choose in [
        ("all", np.ones(5, bool)),
        ("clones", np.array(voices) != "studio"),
        *((s, np.array(voices) == s) for s in voices),
    ]:
        y = data[:, choose].mean(1)
        point = y.mean(0)
        lo, hi = np.quantile(weights @ y, [0.025, 0.975], axis=0)
        groups[label] = {
            k: dict(
                mean=float(m), lo=float(a), hi=float(b), negative_texts=int((y[:, j] < 0).sum())
            )
            for j, (k, m, a, b) in enumerate(zip(names, point, lo, hi, strict=True))
        }
        print(
            label,
            *(
                round(groups[label][k]["mean"], 4)
                for k in (
                    "global_abs",
                    "global_exact",
                    "changed",
                    "blind_audio",
                    "blind_distance",
                    "broken",
                    "repair",
                )
            ),
        )
    with (DOCS / "transfer.csv").open("w", encoding="utf8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["corpus", "uid", "voice", "digest", *names])
        for r in rows:
            w.writerow(
                [r["corpus"], r["uid"], r["sp"], r["digest"], *(r["metrics"][k] for k in names)]
            )
    save(
        DOCS / "transfer.json",
        dict(
            version=version,
            count=len(rows),
            groups=groups,
            delays=DELAYS.tolist(),
            sweeps={r["sp"] + "_" + r["uid"]: r["sweeps"] for r in rows},
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=["record", "verify", "run", "report"])
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    version = verify(a.task == "record")
    print(version, flush=True)
    if a.task in ("run", "report"):
        jobs = [(r, version) for r in examples()]
        if a.task == "report" and any(
            not (ROOT / (r.path.stem + ".json")).is_file() for r, _ in jobs
        ):
            raise ValueError("Incomplete")
        rows = []
        start = time.monotonic()
        for item in stream(one, jobs, a.workers):
            rows.append(item)
            if len(rows) % 10 == 0:
                print(len(rows), round(time.monotonic() - start, 1), flush=True)
        report(rows, version)
