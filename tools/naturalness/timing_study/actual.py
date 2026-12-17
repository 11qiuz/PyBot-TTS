"""Match the two realized spectral displacements using one deterministic control scalar."""

from __future__ import annotations
import argparse
from functools import lru_cache
import numpy as np
from scipy.optimize import brentq
from ..c0_dynamics.control import stream, clean
from ..c0_dynamics.public import pcm_hash
from ..harmonic_study import mixture, examples
from ..similarity_study import (
    study as st,
    bands as old,
    acoustic,
    components as source,
    synthesis as syn,
    registry as reg,
)
from . import base as b, render, waveform as wf, motion
from .base import check

HERE = b.CACHE / "actual"
FILE = b.DOC / "actual.json"
SOURCE = ("rim_edge", "rim_inside")


def tag(record=False):
    check(render.version() == st.read(b.MANIFEST)["version"], "Unknown sources")
    check(wf.version() == st.read(b.DATA / "waveform.json")["version"], "Unknown analysis")
    return b.seal(
        "actual",
        [b.HERE / (k + ".py") for k in ("actual", "render", "waveform", "motion")]
        + [
            b.DOC / "timing-lock.json",
            b.DOC / "signal-lock.json",
            b.MANIFEST,
            b.DATA / "waveform.csv",
        ],
        record,
    )


def records():
    rows = st.read(b.MANIFEST)["rows"]
    idx = {
        (row["uid"], row["carrier"], row["shape"]): row
        for row in rows
        if row["shape"] in (*SOURCE, "000")
    }
    check(len(idx) == 132, "Wrong grid")
    return idx


def solve(a, b0, fn):
    check(a > 0.0 and b0 > 0.0 and np.isfinite([a, b0]).all(), "Invalid endpoints")
    key = SOURCE[int(b0 > a)]
    goal = min(a, b0)
    return (
        key,
        goal,
        float(
            brentq(
                lambda alpha: fn(key, alpha) - goal, 0.0, 1.0, xtol=5e-6, rtol=1e-8, maxiter=40
            )
        ),
    )


def fit(pair, r, oldrows):
    t = pair.clock
    u = r["uid"]
    base = (pair.old, pair.new)[t]
    want = mixture.power(base)
    _, prev = old.shapes(pair)
    left, right = prev("000"), prev("111")
    x, y = old.radius(left), old.radius(right)
    active = x > 0
    d = np.log(np.divide(y, x, out=np.ones_like(x), where=active))
    _, move, meta = motion.treatment(d, base.control.voiced, pair.span, want, active)
    check(
        base.seed == r["seed"]
        and st.token(base.control.voiced.tolist()) == oldrows[u, t, "000"]["voiced"],
        "Different base",
    )

    def generate(key, alpha):
        if alpha == 0.0:
            obj = right
        else:
            end = move(key)
            q = end if alpha == 1.0 else d + alpha * (end - d)
            obj = old.multiply(base, np.exp(q - t * d), want)
            gain = np.log(np.divide(old.radius(obj), y, out=np.ones_like(y), where=active))
            check(
                np.max(abs(motion.shape_change(gain - (q - d), active))) < 1e-8,
                "Unexpected power adjustment",
            )
        check(
            obj.control is base.control
            and obj.seed == base.seed
            and base.highpass == obj.highpass,
            "Carrier drift",
        )
        a = examples.render(obj)
        check(
            len(a) == oldrows[u, t, "000"]["frames"]
            and np.isfinite(a).all()
            and np.max(abs(a)) < 1,
            "Response",
        )
        return a

    reference = generate("000", 0.0)
    check(pcm_hash(reference) == oldrows[u, t, "000"]["sha256"], "Reproduction")

    def spectrum(z):
        return wf.analyze(wf.windows(np.rint(z.astype(float) * 8388608.0) / 8388608.0, 960))

    origin = spectrum(reference)
    history = []

    @lru_cache(maxsize=None)
    def value(k, alpha):
        if alpha == 0.0:
            return 0.0
        audio = generate(k, alpha)
        code = pcm_hash(audio)
        if alpha == 1.0:
            check(code == oldrows[u, t, k]["sha256"], "Changed control endpoint")
        h = wf.distance(origin, spectrum(audio))["hellinger"]
        history.append(dict(shape=k, coefficient=alpha, sha256=code, hellinger=h))
        return h

    first, second = (value(k, 1.0) for k in SOURCE)
    key, goal, alpha = solve(first, second, value)
    achieved = value(key, alpha)
    out = generate(key, alpha)
    p = HERE / u / (str(t) + ".wav")
    code = syn.note(p, out)
    check(
        any(
            row["shape"] == key and row["coefficient"] == alpha and row["sha256"] == code
            for row in history
        ),
        "Repeat scalar response",
    )
    clean()
    return dict(
        target=goal,
        coefficient=alpha,
        achieved=achieved,
        error=abs(achieved - goal),
        base_dose=meta["actions"][key]["gain_db"],
        reduced=key,
        edge=first,
        inside=second,
        history=history,
        sha256=code,
    )


def worker(task):
    seq, h = task
    refs, _, _ = render.material()
    oldrows = records()
    who = None
    for i, r in enumerate(seq, 1):
        file = HERE / r["uid"] / "receipt.json"
        if not file.exists():
            if who is None:
                who = source.speakers_pair()
            pairs, _ = source.endpoints(who, r, refs)
            out = {str(p.clock): fit(p, r, oldrows) for p in pairs}
            st.save(file, dict(source=h, row=r, result=out))
        print(r["uid"], i, len(seq), flush=True)
    return len(seq)


def finish(h, writing):
    _, seq, _ = render.material()
    oldrows = records()
    rows = []
    result = {}
    files = {}
    for r in seq:
        u = r["uid"]
        file = HERE / u / "receipt.json"
        data = st.read(file)
        files[u] = st.sha(file)
        check(data["row"] == r and data["source"] == h, "Changed source")
        for t in (0, 1):
            item = data["result"][str(t)]
            ref = oldrows[u, t, item["reduced"]]
            x = reg.take(
                "timingActual",
                "welt",
                r["corpus"],
                u,
                "physical" + str(t),
                r["text"],
                file.parent / (str(t) + ".wav"),
                item["sha256"],
                carrier=t,
                coefficient=item["coefficient"],
                shape=item["reduced"],
                seed=r["seed"],
                voiced=ref["voiced"],
                command=ref["command"],
            )
            check(x["frames"] == ref["frames"] and 0.0 < x["coefficient"] <= 1.0, "Wrong carrier")
            check(
                item["target"] == min(item["edge"], item["inside"])
                and item["reduced"] == SOURCE[int(item["inside"] > item["edge"])],
                "Wrong goal",
            )
            check(
                all(
                    oldrows[u, t, k]["sha256"]
                    == next(
                        a["sha256"]
                        for a in item["history"]
                        if a["shape"] == k and a["coefficient"] == 1.0
                    )
                    for k in SOURCE
                ),
                "Missing endpoint",
            )
            result[u + "_" + str(t)] = item
            rows.append(x)
    check(len(rows) == len({x["id"] for x in rows}) == 44 and tag() == h, "Missing cases")
    values = dict(anchors=st.sha(reg.REFS), rows=rows, records=files, metadata=result, version=h)
    if writing:
        st.save(FILE, values)
    check(values == st.read(FILE), "Changed observations")
    print(
        "Controls", len(rows), "max error", max(x["error"] for x in result.values()), flush=True
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=("record", "run", "verify", "acoustics"))
    parser.add_argument("--workers", type=int, default=2)
    a = parser.parse_args()
    clean()
    h = tag(a.task == "record")
    if a.task == "record":
        print(h)
        return
    if a.task == "run":
        _, seq, _ = render.material()
        n = a.workers
        check(
            1 <= n <= 4 and sum(stream(worker, [(seq[i::n], h) for i in range(n)], n)) == 22,
            "Incomplete grid",
        )
    finish(h, a.task == "run")
    if a.task == "acoustics":
        contrasts = []
        oldrows = records()
        rows = st.read(FILE)["rows"]
        for row in rows:
            u, t = row["uid"], row["carrier"]
            ref = wf.read(oldrows[u, t, "000"])
            wav = wf.read(row)
            entry = {}
            for ms in (20, 40):
                a0, a1 = (wf.analyze(wf.windows(x, 24 * ms)) for x in (ref, wav))
                entry.update({k + str(ms): v for k, v in wf.distance(a0, a1).items()})
            z = st.read(FILE)["metadata"][u + "_" + str(t)]
            check(abs(entry["hellinger40"] - z["achieved"]) < 1e-12, "Wrong audio distance")
            contrasts.append(dict(uid=u, carrier=t, sha256=row["sha256"], **entry))
        obs = dict(stream(acoustic.point, rows, a.workers))
        st.save(
            b.DOC / "actual-acoustics.json",
            dict(source=st.sha(FILE), measured=contrasts, signals=obs),
        )
        print("Acoustics", len(obs))
    clean()


if __name__ == "__main__":
    main()
