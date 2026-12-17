"""W9b. Compare articulation depth and continuity, independent of phase."""

from __future__ import annotations
import argparse
import numpy as np
from scipy.ndimage import maximum_filter1d, minimum_filter1d
from ..c0_dynamics.control import analyse, stream, clean
from ..c0_dynamics.public import pcm_hash
from ..c0_dynamics.corpus import read, save
from . import (
    legato,
    lingual,
    junctions,
    accents,
    stats,
    comparison,
    corpus,
    source,
    release_test,
    open_controls,
    field_test,
)
from .freeze import lock

NAME = "legato_test"
ROOT = corpus.CACHE / NAME
TESTS = tuple(
    ("joint", a, k)
    for a, k in (
        ("w8", "bands_dip"),
        ("w8", "bands_depth"),
        ("w8", "events_depth"),
        ("w8", "err_full16"),
        ("w8", "err_core28"),
        ("w8", "err_motion1"),
        ("w8", "err_motion2"),
        ("fixed", "bands_depth"),
        ("swapped", "bands_depth"),
        ("matched", "bands_depth"),
        ("matched", "bands_color"),
        ("surface", "bands_color"),
        ("volume", "err_core28"),
        ("swapped", "err_motion1"),
    )
)
PAIRS = tuple(("joint", b) for b in legato.MODES if b != "joint") + (
    ("volume", "w8"),
    ("speed", "w8"),
    ("surface", "volume"),
)


def verify(record=False):
    return lock(
        NAME,
        {"a": release_test.verify()},
        ("legato", "junctions", "legato_test"),
        record=record,
        observed=ROOT.exists(),
        extras=(legato.PROFILE, junctions.PATH),
    )


def measure_motion(y, real=False):
    x = accents.tensor(y, len(y) // 120, real)
    db = x[:, 0]
    out = junctions.rhythm(y)
    for width in (8, 16, 28):
        lft = maximum_filter1d(x[:, :2], 2 * width + 1, axis=0, origin=width)
        rgt = maximum_filter1d(x[:, :2], 2 * width + 1, axis=0, origin=-width)
        dip = np.minimum(lft, rgt) - x[:, :2]
        region = (np.minimum(lft[:, 0], rgt[:, 0]) > -8.0) & (db > -30)
        mask = region & (minimum_filter1d(db, 2 * width + 1) > -14.0)
        # A missing all-loud area is reported with its support, never dropped
        # or treated as a perfect match. Only the larger group is a primary endpoint.
        for prefix, m in (("", region), ("loud_", mask)):
            if not m.any() and not prefix:
                raise ValueError("No speech")
            out[prefix + "n" + str(width)] = int(m.sum())
            for j, tag in enumerate(("full", "core")):
                out[prefix + tag + str(width)] = float(np.mean(dip[m, j])) if m.any() else 0.0
    return out


def junctions_of(y, c, where, ids, real=False):
    peak = accents.peaks(c, y, where, real)
    e = accents.tensor(y, len(c.voiced), real)
    out = []
    for k in ids:
        i = peak[k - 1]["at"]
        j = peak[k]["at"]
        if i > j:
            raise ValueError("Syllable order")
        deep = np.minimum(e[i, :2], e[j, :2]) - e[i : j + 1, :2].min(0)
        out.append([*deep, peak[k]["level"], peak[k]["body"]])
    return np.asarray(out)


def compare(c, sp, w, ref, t, waves):
    # Include all non-paused junctions to cover short phrases, and report
    # the number of sites shared by each utterance's conditions.
    ids = [k for k in range(1, len(w)) if w[k - 1]["pause"] < 35]
    if not ids:
        raise ValueError("Missing internal pairs")
    free = measure_motion(ref, True)
    reference = {}
    for key in ("bands", "events"):
        where, _ = accents.align(t, c, sp, key)
        reference[key] = junctions_of(ref, t, where, ids, True)
    out = {}
    for tag, y in waves.items():
        obs = measure_motion(y)
        row = obs.copy()
        for key, x in free.items():
            if "loud_" not in key:
                row["err_" + key] = abs(obs[key] - x)
        got = junctions_of(y, c, sp, ids)
        row.update(pairs=len(ids), drop=float(got[:, 0].mean()), depth=float(got[:, 1].mean()))
        for key, a in reference.items():
            for j, m in enumerate(("dip", "depth", "apex", "center")):
                row[key + "_" + m] = float(np.mean(abs(got[:, j] - a[:, j])))
        out[tag] = row
    return out


def measure(r, tag):
    if r["sp"] != "welt" or r["part"] not in ("probe", "eval"):
        raise ValueError("Wrong study")
    c = corpus.load(r, True)
    w, b = lingual.load(r)
    u, sp, a = legato.branches(c, r["seed"], w, b)
    y = {k: source.render(s).normalized for k, s in a.items()}
    hashes = {k: pcm_hash(x) for k, x in y.items()}
    if any(len(x) != u.n_samples or np.max(abs(x)) >= 1.0 for x in y.values()):
        raise ValueError("Invalid output")
    ref = corpus.reference(r)
    t = open_controls.load(r) if r["part"] == "probe" else analyse(ref)
    more = compare(u, sp, w, ref, t, y)
    common = field_test.evaluate(r, u, {("plain" if k == "w8" else k): v for k, v in y.items()}, t)
    for k, z in more.items():
        base = common["plain" if k == "w8" else k]
        clash = set(z) & set(base)
        if clash:
            raise ValueError(clash)
        z.update(base)
    clean()
    return dict(
        uid=r["uid"],
        source=r["source"],
        part=r["part"],
        sp=r["sp"],
        scores=more,
        hashes=hashes,
        version=tag,
    )


def one(job):
    r, tag, report, root = job
    p = root / (r["uid"] + ".json")
    if not p.exists() and not report:
        save(p, measure(r, tag))
    z = read(p)
    if (z["version"], z["uid"], z["source"], z["part"]) != (tag, r["uid"], r["source"], r["part"]):
        raise ValueError("Stale study")
    return z


def run(tag, workers, report, part="probe", name=NAME):
    if part == "eval" and name == NAME:
        raise ValueError("Separate registration required")
    rows = list(
        stream(
            one, [(r, tag, report, corpus.CACHE / name) for r in corpus.rows(part, "welt")], workers
        )
    )
    out = comparison.describe(rows, TESTS, PAIRS)
    stats.export(name, rows, out)
    for a, b, k in TESTS:
        z = out["contrasts"][a + "-" + b][k]
        print(a, b, k, *[round(z[j], 3) for j in ("mean", "lo", "hi", "negative")])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("record", "verify", "run", "report"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    tag = verify(a.task == "record")
    print(tag, flush=True)
    if a.task in ("run", "report"):
        run(tag, a.workers, a.task == "report")
