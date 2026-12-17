"""Blind recovery, gain-coordinate robustness and sham trials on a separate C0 subset."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import time
import numpy as np

from .coincidence import field, trees, VOICES
from .control import DB, load, level, select, stream
from .coordinates import levels, weights, move
from .corpus import CACHE, DOCS, read, save, digest
from .features import observation
from .intervention import interp, pad
from .lag_filter import estimate_lag, weights_lag
from .lesion import lesion
from .posterior import Prior, estimate
from .render import speech
from .stats import summarize
from .study_lock import lock
from .timing import evidence, global_estimate, local_estimate

ROOT = CACHE / "restore"
MODULES = ("coordinates", "timing", "lag_filter", "lesion", "coincidence", "posterior", "recovery")
DELAYS = np.arange(-8, 9)
CASES = ("A", "B", "weak", "common", "clean")
POLICY = Prior(0.60, 0.03, 0.95)
FITS = DOCS / "restore-fits.json"


def trained():
    """Bind numeric parameters, including the transferred classifier, before evaluation."""
    from hashlib import sha256

    def sha(x):
        return sha256(np.ascontiguousarray(x).tobytes()).hexdigest()

    return {
        s: dict(
            weights=[sha(w) for v in (False, True) for w in weights(s, voiced=v).values()],
            linear=sha(weights_lag(s)),
            trees=[sha(x) for x in trees(s)],
        )
        for s in VOICES
    }


def verify(record=False):
    started = (ROOT / "restore").exists()
    if record and not started and not FITS.exists():
        save(FITS, trained())
    if read(FITS) != trained():
        raise ValueError("Numeric timing estimates changed")
    return lock("restore", MODULES, extra=(FITS,), record=record, started=started)


def blind(x, v, sp):
    return estimate(field(x, v, sp), v, POLICY, penalty=7.0, minimum=0.3)


def rotate(x):
    """Break timing evidence while keeping all level samples and normalized shapes."""
    rms_column = x[:, [0]]
    return rms_column + np.roll(x - rms_column, len(x) // 2, axis=0)


def global_probe(x, sp):
    t = np.arange(len(x))

    def decide(z):
        return global_estimate(*evidence(z, sp))[0]

    rows = []
    for delay in DELAYS:
        z = x + (interp(x[:, 0], t + delay) - x[:, 0])[:, None]
        rows.append((decide(z), decide(rotate(z))))
    return np.array(rows)


def observe(c, seed):
    q = pad(c)
    return observation(speech(q, seed), q)


def rms(x):
    return float(np.mean(x**2) ** 0.5)


def score(ref, observed, v):
    diff = observed[v] - ref[v]
    return dict(audio=float(diff[:, -1].std()), bands=rms(diff[:, :-1] - diff[:, -1].mean()))


def fixed(c, lag):
    return move(c, level(c.log_env) / DB, np.arange(len(lag)) + lag)


def alternative(c, x, y, clean, w):
    """Synchronous trajectory with only P=x@w detached from the other coordinates."""
    p = levels(c.log_env) @ w
    out = clean.copy()
    out.log_env += (DB * (interp(p, y) - interp(p, x)))[:, None]
    return out


def compare(c, sp, seed, case):
    if case not in CASES:
        raise ValueError(case)
    if case == "clean":
        target = bad = c
        gt = np.zeros(len(c.voiced))
        support = np.ones_like(c.voiced)
    else:
        item = lesion(
            c,
            seed + 40285,
            severity={"weak": 0.55, "common": 0.0}.get(case, 1.0),
            type_b=case == "B",
        )
        target, bad, gt, support = item.clean, item.broken, item.inverse, item.support
    x = levels(bad.log_env)
    v = bad.voiced
    if not np.array_equal(target.voiced, v) or v.sum() < 5:
        raise ValueError("Voiced masks differ or insufficient")
    k = blind(x, v, sp)
    choices = dict(base=np.zeros_like(k), blind=k)
    if case in ("A", "B", "weak"):
        choices.update(known=gt, neg=-k, rotate=blind(rotate(x), v, sp))
    # Two cheaper deterministic baselines are scored in control space only.
    methods = dict(
        dp=local_estimate(*evidence(x, sp, voiced=True), v), linear=estimate_lag(bad, sp)
    )
    ref = observe(target, seed)
    tgt = level(target.log_env) / DB

    def evaluate_offset(q, render):
        outcome = fixed(bad, q)
        d = level(outcome.log_env) / DB - tgt
        measurements = dict(
            gain=rms(d[v]),
            lag=5 * rms((q - gt)[v]),
            changed=float((abs(q[v]) > 0.2).mean()),
            mean_abs_ms=5 * float(abs(q[v]).mean()),
        )
        if render:
            obs = ref if (outcome.log_env == target.log_env).all() else observe(outcome, seed)
            measurements.update(score(ref, obs, v))
        return measurements

    result = {a: evaluate_offset(q, True) for a, q in choices.items()}
    result.update({a: evaluate_offset(q, False) for a, q in methods.items()})
    if case in ("A", "B"):
        for mode, w in weights(sp, voiced=True).items():
            out = alternative(c, item.x, item.y, target, w)
            if mode == "level":
                if not np.allclose(out.log_env, bad.log_env, atol=1.0e-8, rtol=1.0e-8):
                    raise ValueError("Level arm differs from base lesion")
                continue
            result[mode] = dict(
                gain=rms((level(out.log_env) / DB - tgt)[v]), **score(ref, observe(out, seed), v)
            )
    return dict(metrics=result, support=float(support[v].mean()) if case != "clean" else 0.0)


def one(args):
    r, version = args
    dest = ROOT / r["fold"] / (r["uid"] + ".json")
    if dest.exists():
        z = read(dest)
        if z["version"] != version or z["source"] != r["source"]:
            raise ValueError("Stale timing trial")
        return z
    c = load(r)
    pick = global_probe(levels(c.log_env), r["sp"])
    cases = {k: compare(c, r["sp"], r["seed"], k) for k in CASES}
    data = dict(
        uid=r["uid"],
        sp=r["sp"],
        source=r["source"],
        version=version,
        pick=pick.tolist(),
        cases=cases,
    )
    save(dest, data)
    return data


def report(rows, path, version):
    def aggregate(fn, primary=False):
        groups = defaultdict(list)
        for r in rows:
            groups[r["sp"]].append(fn(r))
        return summarize(groups, primary=primary)

    def timing(r, k):
        return np.array(r["pick"])[:, k] + DELAYS

    glob = {}
    for k, mode in enumerate(("intact", "rotated")):
        glob[mode] = dict(
            exact=aggregate(lambda r: (timing(r, k) == 0).mean()),
            mae=aggregate(lambda r: abs(timing(r, k)).mean() * 5),
            false=aggregate(lambda r: int(timing(r, k)[8] != 0)),
            hit_counts=np.sum([timing(r, k) == 0 for r in rows], axis=0).tolist(),
        )
        print(mode, "global, exact, ms", glob[mode]["exact"]["mean"], glob[mode]["mae"]["mean"])

    reports = {}
    fields = ("lag", "gain", "changed", "mean_abs_ms", "audio", "bands")
    with (path / "restore.csv").open("w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        writer.writerow(["speaker", "sentence", "case", "arm", "support", *fields])
        for case in CASES:
            for r in rows:
                item = r["cases"][case]
                for a, values in item["metrics"].items():
                    writer.writerow(
                        [
                            r["sp"],
                            r["uid"],
                            case,
                            a,
                            item["support"],
                            *(values.get(k, "") for k in fields),
                        ]
                    )

            def value(r, a, k):
                return r["cases"][case]["metrics"][a][k]

            keys = rows[0]["cases"][case]["metrics"]
            means = {a: {k: aggregate(lambda r: value(r, a, k)) for k in keys[a]} for a in keys}
            contrasts = {}
            pairs = [(a, "base") for a in keys if a != "base"]
            pairs.extend(("blind", a) for a in ("known", "rotate", "dp", "linear") if a in keys)
            if "pooled" in keys:
                pairs.extend([("pooled", "half"), ("pooled", "geometric"), ("pooled", "pair")])
            for a, b in pairs:
                contrasts[a + "-" + b] = {}
                for k in keys[a]:
                    if k in keys[b] and k in ("gain", "lag", "audio", "bands"):
                        test = (a, b, k) == ("blind", "base", "audio") and case in ("A", "B")
                        stats = aggregate(lambda r: value(r, a, k) - value(r, b, k), test)
                        stats["negative"] = sum(value(r, a, k) < value(r, b, k) for r in rows)
                        contrasts[a + "-" + b][k] = stats
            reports[case] = dict(
                means=means,
                contrasts=contrasts,
                support=aggregate(lambda r: r["cases"][case]["support"]),
            )
            st = contrasts["blind-base"]["audio"]
            print(
                case,
                "base, blind, change, ci, n_better",
                np.round(
                    [
                        means["base"]["audio"]["mean"],
                        means["blind"]["audio"]["mean"],
                        st["mean"],
                        st["lo"],
                        st["hi"],
                    ],
                    4,
                ),
                st["negative"],
            )
    save(
        path / "restore.json",
        dict(version=version, count=len(rows), global_delay=glob, local=reports),
    )
    with (path / "global.csv").open("w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        writer.writerow(["speaker", "sentence", "true_repair_ms", "blind_ms", "rotated_ms"])
        for r in rows:
            for d, (a, b) in zip(DELAYS, r["pick"], strict=True):
                writer.writerow([r["sp"], r["uid"], -d * 5, a * 5, b * 5])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("record", "verify", "pilot", "restore", "report"))
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    if args.task == "pilot":
        version = digest(str(trained()) + "-pilot")
    else:
        version = verify(args.task == "record")
    print(version, flush=True)
    if args.task not in ("record", "verify"):
        fold = "pilot" if args.task == "pilot" else "restore"
        jobs = [(r, version) for r in select([fold])]
        if args.task == "report" and any(
            not (ROOT / fold / (r["uid"] + ".json")).exists() for r, _ in jobs
        ):
            raise ValueError("Missing trial")
        rows = []
        start = time.monotonic()
        for x in stream(one, jobs, args.workers):
            rows.append(x)
            if len(rows) % 6 == 0 or len(rows) == 1:
                print(len(rows), round(time.monotonic() - start, 1), flush=True)
        report(rows, DOCS if fold == "restore" else ROOT / fold, version)
