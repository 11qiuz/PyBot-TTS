"""W85b. Independent pitch level and trajectory changes at a frozen clock."""

from __future__ import annotations

import argparse
from dataclasses import replace
from unittest.mock import patch
import numpy as np

from ..c0_dynamics.corpus import read, fingerprint
from ..c0_dynamics.public import pcm_hash
from ..c0_dynamics.control import HOP, clean, stream
from ..cyber_r4.say import write_wave
from ..harmonic_study import mixture
from ..phrase_study import actor, syllable
from ..segment_study import speak
from ..source_study import acting, ear
from . import study as st, separation as sep, scenes

NAME = "factor"
INDEX = st.DOCS / (NAME + ".json")
DEPS = (*sep.DEPS, NAME)
TEXTS = ("original", "short")
ARMS = ("base", "level", "shape", "both", "explicit")
OUT = st.DEST / "factor"


def tag(record=False):
    if sep.tag() != read(sep.INDEX)["version"]:
        raise ValueError("Trace changed")
    return st.lock(NAME, DEPS, record, (sep.INDEX, ear.LIB))


def split(p, voiced, ids, d, rate=0.62):
    """Closest-to-flat level shift with prescribed mean and feasible complementary shape.

    For each edge both u = diff(level) and diff(d) - u must be legal.
    Zero and diff(d) are feasible. Hence the feasible edge intervals include
    zero. Propagating from the immutable exterior gives tight lower/upper paths.
    Constant clipping between them is itself feasible (min/max closure).
    A single Lagrange multiplier enforces the mean, giving the least-squares
    solution even with both exterior neighbours voiced.
    """
    p = np.asarray(p, float)
    voiced = np.asarray(voiced, bool)
    ids = np.asarray(ids)
    d = np.asarray(d, float)
    if (
        p.ndim != 1
        or voiced.shape != p.shape
        or not np.isfinite(p).all()
        or ids.ndim != 1
        or ids.shape != d.shape
        or len(d) < 4
        or not np.issubdtype(ids.dtype, np.integer)
        or ids[0] < 0
        or ids[-1] >= len(p)
        or np.any(np.diff(ids) <= 0)
        or not np.isfinite(d).all()
        or not np.all(voiced[ids])
        or not 0 < rate <= 3.0
    ):
        raise ValueError("Invalid level projection")
    step = np.diff(p)
    active = voiced[1:] & voiced[:-1]
    step_limit = np.where(active, np.maximum(rate, abs(step)), np.inf)
    cmd = np.zeros_like(p)
    cmd[ids] = d
    change = np.diff(cmd)
    if np.any(abs(step + change) > step_limit + 1.0e-7):
        raise ValueError("Full target is not feasible")
    # Remove tiny rounding discrepancies already present in the feasible target.
    step_limit = np.maximum(step_limit, abs(step + change))
    lo = np.maximum(-step_limit - step, step + change - step_limit)
    hi = np.minimum(step_limit - step, step + change + step_limit)
    support = np.zeros(len(p), bool)
    support[ids] = True
    lower = np.where(support, min(0.0, d.min()), 0.0)
    upper = np.where(support, max(0.0, d.max()), 0.0)
    for i in ids:
        if i > 0:
            lower[i] = max(lower[i], lower[i - 1] + lo[i - 1])
            upper[i] = min(upper[i], upper[i - 1] + hi[i - 1])
    for i in ids[::-1]:
        if i + 1 < len(p):
            lower[i] = max(lower[i], lower[i + 1] - hi[i])
            upper[i] = min(upper[i], upper[i + 1] - lo[i])
    x, y = lower[ids], upper[ids]
    if (d < x - 1e-7).any() or (d > y + 1e-7).any():
        raise ValueError("Lost feasible target")
    left, right = x.min(), y.max()
    for _ in range(70):
        middle = 0.5 * (left + right)
        if np.clip(middle, x, y).sum() < d.sum():
            left = middle
        else:
            right = middle
    level = np.clip(0.5 * (left + right), x, y)
    if abs(level.mean() - d.mean()) > 1e-7:
        raise ValueError("Mean mismatch")
    for intervention in (level, d - level):
        cmd[ids] = intervention
        if np.any(abs(step + np.diff(cmd)) > step_limit + 1.0e-7):
            raise ValueError("Infeasible split")
    return dict(base=0 * d, level=level, shape=d - level, both=d, explicit=d)


def fixed(base, low):
    x = base.src.control
    y = low.src.control
    ids = syllable.active(base, 0)
    old = ear.st(x.f0_hz)
    delta = ear.st(y.f0_hz) - old
    mask = np.isin(np.arange(len(old)), ids)
    if (
        not np.array_equal(x.voiced, y.voiced)
        or not np.array_equal(base.spans, low.spans)
        or np.any(delta[~mask])
    ):
        raise ValueError("Changed support")
    return ids, delta[ids]


def assign(item, ids, change):
    shift = np.zeros_like(item.src.control.f0_hz, dtype=float)
    shift[ids] = change
    original = item.src
    p = original.control
    if np.any(~p.voiced[ids]):
        raise ValueError("Unvoiced pitch edit")
    if not shift.any():
        return item
    src = acting.retune(original, shift, balance=False)
    keep = shift == 0.0
    for key in ("magnitude_h", "magnitude_n"):
        getattr(src, key)[keep] = getattr(original, key)[keep]
    q = src.control
    if not np.array_equal(p.voiced, q.voiced) or not np.array_equal(q.f0_hz[keep], p.f0_hz[keep]):
        raise ValueError("Changed a neighbour")
    if not np.allclose(ear.st(q.f0_hz) - ear.st(p.f0_hz), shift, atol=1.0e-6, rtol=0):
        raise ValueError("Tone contrast changed")
    active = p.voiced[1:] & p.voiced[:-1]

    def leap(c):
        return np.abs(np.diff(ear.st(c.f0_hz)))[active]

    if np.any(leap(q) > np.maximum(0.62, leap(p)) + 1.0e-6):
        raise ValueError("Excessive jump")
    if not np.allclose(mixture.power(src), mixture.power(original), atol=1.0e-15, rtol=1.0e-7):
        raise ValueError("Power mismatch")
    return replace(item, src=src)


def timing(z):
    rec = z.receipt
    return dict(
        length=len(z.audio),
        units=[[u[k] for k in ("start", "rime", "end")] for u in rec["units"]],
        rests=[[r[k] for k in ("requested", "start", "stop")] for r in rec["rests"]],
    )


def describe(z, item, center):
    u = z.receipt["units"][0]
    lo, hi = [round(u[k] / HOP) for k in ("rime", "end")]
    pitch = ear.pitch(z.audio, len(z.audio) // HOP, center)[lo:hi]
    hz = pitch[pitch > 0]
    src = item.src.control
    cmd = src.f0_hz[syllable.active(item, 0)]

    def summarize(a):
        x = 12 * np.log2(a / center)
        return dict(mean=float(x.mean()), samples=len(x), hz=sep.points(a), st=sep.points(x))

    return dict(
        command=summarize(cmd), delivered=summarize(hz), sha256=pcm_hash(z.audio), clock=timing(z)
    )


def factor(person, sp, name):
    text = sep.CASES[name][1]
    p, marks = speak.compile_line(text)
    q, marks2 = speak.compile_line(text.replace("雨", "[字调 3]雨", 1))
    if marks or marks2 or q.speech.text != p.speech.text:
        raise ValueError("Text changed")
    a, changes = person.prepare(p, marks, st.SEED)
    base, _, first = scenes.record(person, a, p, changes, "base")
    explicit, _, target = scenes.record(person, a, q, changes, "base")
    ids, d = fixed(first, target)
    c = first.src.control
    doses = split(ear.st(c.f0_hz), c.voiced, ids, d)
    rows = {}
    waves = {}
    emit = actor.emit
    for arm in ARMS:
        if arm == "base":
            z, item = base, first
        elif arm == "explicit":
            z, item = explicit, target
        else:
            item = assign(first, ids, doses[arm])
            audit = []

            def apply(s, t, strict):
                if audit:  # The second invocation builds the untouched reference clock.
                    audit.append("clock")
                    return emit(s, t, strict)
                audit.append("signal")
                if not np.array_equal(t.item.src.control.f0_hz, first.src.control.f0_hz):
                    raise ValueError("Base pitch drift")
                return emit(s, replace(t, item=item), strict)

            with patch.object(actor, "emit", apply):
                z = scenes.run(person, a, p, changes, "base")
            if audit != ["signal", "clock"]:
                raise ValueError("Unexpected emission")
        row = describe(z, item, a.center)
        if row["sha256"] != z.receipt["sha256"] or row["clock"] != timing(base):
            raise ValueError("Wrong clock or delivery hash")
        if (
            arm == "base"
            and row["sha256"] != read(sep.INDEX)["cases"][st.key(sp, name)]["3"]["sha256"]
        ):
            raise ValueError("Changed W85a base")
        if (
            name == "original"
            and arm == "explicit"
            and row["sha256"] != read(scenes.INDEX)["cases"][sp + "_rain"]["low"]["pcm"]
        ):
            raise ValueError("Changed W84a low")
        row["change"] = doses[arm].tolist()
        rows[arm] = row
        waves[arm] = z.audio
    return (
        dict(arms=rows, script=text, hz=float(a.center), voiced_frames=ids.astype(int).tolist()),
        waves,
    )


def path(sp, name, arm):
    if sp not in st.SP or name not in TEXTS or arm not in ARMS:
        raise ValueError("Unknown contrast")
    return OUT / (sp + "-" + name + "-" + arm + ".wav")


def check(data):
    if set(data) != {st.key(s, n) for s in st.SP for n in TEXTS}:
        raise ValueError("Study grid")
    for s in st.SP:
        for n in TEXTS:
            d = data[st.key(s, n)]["arms"]
            if set(d) != set(ARMS):
                raise ValueError("Missing arm")
            for k, r in d.items():
                if fingerprint(path(s, n, k)) != r["sha256"] or r["clock"] != d["base"]["clock"]:
                    raise ValueError("Changed audio")
            x = np.array(d["level"]["change"])
            y = np.array(d["shape"]["change"])
            if (
                abs(x.mean() - np.mean(d["both"]["change"])) > 1e-8
                or abs(y.mean()) > 1e-8
                or not np.allclose(x + y, d["both"]["change"], rtol=0, atol=1e-8)
            ):
                raise ValueError("Level or decomposition mismatch")
    return data


def batch(sp):
    actor_ = scenes.enroll(sp)
    data = {}
    for n in TEXTS:
        row, waves = factor(actor_, sp, n)
        for arm, y in waves.items():
            target = path(sp, n, arm)
            if not target.exists():
                write_wave(target, y, 24000)
        data[st.key(sp, n)] = row
        print(sp, n, len(waves), flush=True)
        clean()
    return data


def main():
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=("record", "run", "verify"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    h = tag(a.task == "record")
    if a.task == "run":
        OUT.mkdir(parents=True, exist_ok=True)
        groups = stream(batch, list(st.SP), a.workers)
        st.preserve(
            INDEX, dict(version=h, cases=check({k: g for q in groups for k, g in q.items()}))
        )
    if a.task != "record":
        doc = read(INDEX)
        if doc["version"] != h:
            raise ValueError("Changed method")
        print("Checked", len(check(doc["cases"])) * len(ARMS), flush=True)


if __name__ == "__main__":
    main()
