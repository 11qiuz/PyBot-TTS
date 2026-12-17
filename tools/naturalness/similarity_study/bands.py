"""SV9. Isolate the combined spectral magnitude under a frozen carrier and control."""

from __future__ import annotations

from dataclasses import replace
from itertools import product
import argparse
import numpy as np
from ..c0_dynamics.control import stream, clean
from ..c0_dynamics.excitation import HZ
from ..c0_dynamics.public import pcm_hash
from ..harmonic_study import examples, mixture
from ..register_study import legato
from ..source_study import ear
from . import components as source, registry as reg, study as st, acoustic, synthesis as syn

NAME = "bands"
FILE = st.DOCS / (NAME + ".json")
DEST = st.CACHE / NAME
CELLS = tuple("".join(s) for s in product("01", repeat=3))
KINDS = (*CELLS, "static", "variation", "reverse")
HOME = ("000", "111")
PARENT = (("00000", "00010"), ("11101", "11111"))


def tag(record=False):
    if source.tag() != st.read(source.FILE)["version"]:
        raise ValueError("Prior grid changed")
    return st.lock(
        NAME,
        [st.HERE / (k + ".py") for k in (NAME, "components", "registry", "synthesis", "acoustic")]
        + [
            source.FILE,
            st.DOCS / "components-lock.json",
            st.DOCS / "judge-lock.json",
            reg.REFS,
            ear.LIB,
        ],
        record,
    )


def weights(hz):
    def ramp(a, b):
        return 0.5 - 0.5 * np.cos(np.pi * np.clip((hz - a) / (b - a), 0, 1))

    hi = ramp(3300, 4020)
    upper = ramp(300, 450)
    items = np.stack([1 - upper, upper - hi, hi])
    if not np.allclose(items.sum(0), 1, rtol=0, atol=1e-14) or items.min() < 0:
        raise ValueError("Invalid band partition")
    return items


def parts(delta, v):
    if delta.ndim != 2 or len(delta) != len(v) or v.dtype != bool or not np.isfinite(delta).all():
        raise ValueError("Shape of spectral grid")
    static = np.zeros_like(delta)
    for flag in (False, True):
        which = v == flag
        if which.any():
            static[which] = np.mean(delta[which], axis=0)
    cuts = np.r_[0, np.nonzero(np.diff(v))[0] + 1, len(v)]
    rev = np.empty_like(delta)
    for a, b in zip(cuts[:-1], cuts[1:], strict=True):
        rev[a:b] = delta[a:b][::-1]
    if not np.allclose(rev.sum(0), delta.sum(0), rtol=1e-9, atol=1e-9):
        raise ValueError("Timing reordering")
    return dict(static=static, variation=delta - static, reverse=rev)


def multiply(src, gain, want):
    if not np.isfinite(gain).all() or np.any(gain <= 0) or gain.shape != src.magnitude_h.shape:
        raise ValueError("Invalid gain")
    alt = replace(src, magnitude_h=src.magnitude_h * gain, magnitude_n=src.magnitude_n * gain)
    out = legato.power(alt, want)
    if (
        out.control is not src.control
        or out.cfg is not src.cfg
        or out.seed != src.seed
        or out.highpass != src.highpass
    ):
        raise ValueError("Carrier drift")
    if not np.allclose(mixture.power(out), want, rtol=1e-7, atol=1e-16):
        raise ValueError("Energy normalization")
    if not np.allclose(
        np.arctan2(out.magnitude_n, out.magnitude_h),
        np.arctan2(src.magnitude_n, src.magnitude_h),
        rtol=0,
        atol=1e-9,
    ):
        raise ValueError("Changed air allocation")
    return out


def radius(src):
    return np.hypot(src.magnitude_h, src.magnitude_n)


def shapes(pair):
    t = pair.clock
    a, b = pair.old, pair.new
    target = (a, b)[t]
    want = mixture.power(target)
    ra, rb = radius(a), radius(b)
    if np.any((ra > 0) != (rb > 0)) or ra.shape[1] != len(HZ):
        raise ValueError("Unmatched spectral support")
    gain = np.divide(rb, ra, out=np.ones_like(ra), where=ra > 0)
    # Per-frame reference magnitude is in the local carrier's power units.
    alt = multiply(target, np.reciprocal(gain) if t else gain, want)
    left, right = (alt, target) if t else (target, alt)
    x, y = radius(left), radius(right)
    d = np.log(np.divide(y, x, out=np.ones_like(x), where=x > 0))
    mask = weights(HZ)
    extra = parts(d, target.control.voiced)
    summary = dict(
        meandb=(20 / np.log(10) * (d @ mask.T / mask.sum(1)).mean(0)).tolist(),
        maximum=float(np.max(abs(d)) * 20 / np.log(10)),
        highpass=float(target.highpass),
        other_highpass=float((b, a)[t].highpass),
        active=int((x > 0).sum()),
        frames=len(x),
        registers=dict(
            voiced=int(target.control.voiced.sum()), unvoiced=int((~target.control.voiced).sum())
        ),
    )

    def operator(k):
        if k in HOME:
            return (left, right)[HOME.index(k)]
        if k in CELLS:
            q = d * (np.array(list(k), int) @ mask)[None, :]
        else:
            q = extra[k]
        return multiply(target, np.exp(q - t * d), want)

    return summary, operator


def run_case(who, r, refs, parents, pilot=False):
    pairs, _ = source.endpoints(who, r, refs)
    results = {}
    for pair in pairs:
        t = pair.clock
        summary, render = shapes(pair)
        baseline = (pair.old, pair.new)[t]
        test = parents[r["uid"], PARENT[t][t]]
        data = {}
        for kind in KINDS:
            alt = render(kind)
            y = examples.render(alt)
            h = pcm_hash(y)
            if kind == HOME[t] and h != test["sha256"]:
                raise ValueError("Home mismatch")
            if len(y) != test["frames"] or baseline.control is not alt.control:
                raise ValueError("Unexpected clock")
            arm = "b" + str(t) + "_" + kind
            if not pilot and syn.note(DEST / r["uid"] / (arm + ".wav"), y) != h:
                raise ValueError("PCM mismatch")
            data[kind] = dict(sha256=h, frames=len(y), carrier=t)
        results[str(t)] = dict(meta=summary, variants=data)
    clean()
    return results


def registered():
    refs, seq = source.registered()
    parent = {
        (r["uid"], r["cell"]): r
        for r in st.read(source.FILE)["rows"]
        if r["cell"] in sum(PARENT, ())
    }
    if len(parent) != 88:
        raise ValueError("Wrong parent set")
    return refs, seq, parent


def worker(job):
    seq, h = job
    refs, _, parents = registered()
    who = None
    for i, r in enumerate(seq, 1):
        p = DEST / r["uid"] / "record.json"
        if not p.exists():
            if who is None:
                who = source.speakers_pair()
            record = run_case(who, r, refs, parents)
            st.save(p, dict(version=h, row=r, record=record))
        print(r["uid"], i, len(seq), flush=True)
    return len(seq)


def finalize(h):
    _, seq, originals = registered()
    allcases, meta, rows = {}, {}, []
    for r in seq:
        uid = r["uid"]
        p = DEST / uid / "record.json"
        doc = st.read(p)
        allcases[uid] = st.sha(p)
        if doc["version"] != h or doc["row"] != r or set(doc["record"]) != {"0", "1"}:
            raise ValueError("Unexpected input")
        for t in (0, 1):
            q = doc["record"][str(t)]
            meta[uid + "_" + str(t)] = q["meta"]
            if set(q["variants"]) != set(KINDS):
                raise ValueError("Unbalanced treatments")
            ref = originals[uid, PARENT[t][t]]
            for kind, item in q["variants"].items():
                arm = "b" + str(t) + "_" + kind
                x = reg.take(
                    NAME,
                    "welt",
                    r["corpus"],
                    uid,
                    arm,
                    r["text"],
                    p.parent / (arm + ".wav"),
                    item["sha256"],
                    seed=r["seed"],
                    carrier=t,
                    shape=kind,
                    command=ref["command"],
                    voiced=ref["voiced"],
                )
                if (
                    x["frames"] != ref["frames"]
                    or item["frames"] != ref["frames"]
                    or item["carrier"] != t
                ):
                    raise ValueError("Changed clock")
                if kind == HOME[t] and x["sha256"] != ref["sha256"]:
                    raise ValueError("Unmatched source")
                rows.append(x)
    hashes = {r["sha256"] for r in rows}
    if (
        len(rows) != 484
        or len({r["id"] for r in rows}) != len(rows)
        or hashes & {r["sha256"] for r in st.read(reg.REFS)}
        or tag() != h
    ):
        raise ValueError("Record mismatch")
    st.save(
        FILE,
        dict(version=h, records=allcases, metadata=meta, rows=rows, anchors=st.sha(reg.REFS)),
    )
    print(len(rows), len(hashes), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=("record", "run", "acoustics", "verify"))
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    clean()
    h = tag(a.task == "record")
    if a.task == "record":
        print(h)
        return
    if a.task == "run":
        _, seq, _ = registered()
        n = max(1, min(len(seq), a.workers))
        if sum(stream(worker, [(seq[j::n], h) for j in range(n)], a.workers)) != len(seq):
            raise ValueError("Missing cases")
    elif not FILE.exists():
        raise FileNotFoundError(FILE)
    finalize(h)
    if a.task == "acoustics":
        obs = dict(stream(acoustic.point, acoustic.samples(st.read(FILE)["rows"]), a.workers))
        st.save(
            st.DOCS / (NAME + "-acoustics.json"),
            dict(source=st.sha(FILE), code=st.sha(st.HERE / "acoustic.py"), signals=obs),
        )
        print("Observations", len(obs))


if __name__ == "__main__":
    main()
