"""SV10. Rebuild SV9 endpoints and move only their positive spectral gains."""

from __future__ import annotations
import argparse
import numpy as np
from ..c0_dynamics.control import clean, stream, HOP, SR
from ..c0_dynamics.public import pcm_hash
from ..harmonic_study import examples, mixture
from ..similarity_study import (
    bands as old,
    components as source,
    acoustic,
    registry as reg,
    synthesis as syn,
    study as st,
)
from . import base as b, motion
from .base import check


def version(record=False):
    check(old.tag() == st.read(old.FILE)["version"], "Prior synthesis changed")
    paths = [b.HERE / x for x in ("render.py", "motion.py")]
    paths += [
        st.HERE / (nm + ".py")
        for nm in ("bands", "synthesis", "registry", "components", "study", "acoustic")
    ]
    return b.seal(
        "timing", [*paths, old.FILE, source.FILE, reg.REFS, st.DOCS / "bands-lock.json"], record
    )


def material():
    refs, seq, _ = old.registered()
    prior = {
        (r["uid"], r["carrier"], r["shape"]): r
        for r in st.read(old.FILE)["rows"]
        if r["shape"] in b.END.values()
    }
    check(len(prior) == 88, "Missing SV9 cells")
    return refs, seq, prior


def dirname(uid):
    check(uid.isidentifier(), "Bad case")
    return b.CACHE / "renders" / uid


def label(t, k):
    return "t" + str(t) + "_" + k


def run_pair(pair, meta, r, prior, *, pilot):
    t = pair.clock
    base = (pair.old, pair.new)[t]
    v = base.control.voiced
    want = mixture.power(base)
    check(SR == 24000 and HOP == 120, "Wrong frame ratio")
    landmarks = np.array([[x["start"], x["rime"], x["end"]] for x in meta["units"]])
    check(np.array_equal(landmarks, pair.span * HOP), "Landmark mismatch")
    _, prev = old.shapes(pair)
    left, right = prev("000"), prev("111")
    x, y = old.radius(left), old.radius(right)
    active = x > 0
    d = np.log(np.divide(y, x, out=np.ones_like(x), where=active))
    plan, move, record = motion.treatment(d, v, pair.span, want, active)
    uid = r["uid"]
    ref = prior[uid, t, "111"]
    check(
        st.token(v.tolist()) == ref["voiced"] and base.seed == r["seed"],
        "Voicing or seed mismatch",
    )

    def project(q):
        return old.multiply(base, np.exp(q - t * d), want)

    def signal(alt):
        check(
            alt.control is base.control
            and alt.seed == base.seed
            and alt.highpass == base.highpass,
            "Drift",
        )
        wav = examples.render(alt)
        check(
            len(wav) == ref["frames"] == meta["frames"]
            and np.isfinite(wav).all()
            and 0.0001 < np.max(abs(wav)) < 1.0,
            "Unexpected output",
        )
        return wav

    # Re-encode the aligned endpoint and independently undo the complete permutation.
    raw = signal(project(d))
    restored = move("111")[plan.index]
    check(np.array_equal(restored, d), "Not reversible")
    recovered = signal(project(restored))
    check(
        np.array_equal(raw, recovered) and pcm_hash(raw) == pcm_hash(recovered),
        "Different restored audio",
    )
    record["roundtrip"] = dict(
        reencoded=pcm_hash(raw), restored=pcm_hash(recovered), original=ref["sha256"]
    )
    rows = {}
    for k in b.KINDS:
        q = move(k)
        alt = right if np.array_equal(q, d) else project(q)
        rad = old.radius(alt)
        check(np.array_equal(active, rad > 0), "Support changed")
        relative = np.log(np.divide(rad, y, out=np.ones_like(y), where=active))
        err = motion.shape_change(relative - (q - d), active)
        largest = float(np.max(abs(err)))
        check(largest < 1e-8, "Different shape after power compensation")
        record["actions"][k]["error"] = largest
        audio = signal(alt)
        h = pcm_hash(audio)
        if k == "000":
            record["roundtrip"]["peak_difference"] = float(np.max(abs(audio.astype(float) - raw)))
            check(record["roundtrip"]["peak_difference"] < 1e-6, "Significant baseline rescaling")
        if k in b.END:
            check(h == prior[uid, t, b.END[k]]["sha256"], "Did not reproduce SV9 " + k)
        if not pilot:
            path = dirname(uid) / (label(t, k) + ".wav")
            check(syn.note(path, audio) == h, "Wave check")
        rows[k] = h
    clean()
    return dict(meta=record, rows=rows)


def render(who, r, refs, prior, pilot=False):
    clean()
    pairs, both = source.endpoints(who, r, refs)
    return {
        str(p.clock): run_pair(p, u, r, prior, pilot=pilot)
        for p, u in zip(pairs, both, strict=True)
    }


def worker(job):
    seq, ver = job
    refs, _, prior = material()
    who = None
    for i, r in enumerate(seq, 1):
        p = dirname(r["uid"]) / "record.json"
        if not p.exists():
            if who is None:
                who = source.speakers_pair()
            x = render(who, r, refs, prior)
            st.save(p, dict(version=ver, input=r, cases=x))
        print("Rendered", r["uid"], i, len(seq), flush=True)
    return len(seq)


def finish(h, writing):
    _, seq, prior = material()
    items = []
    metadata = {}
    seen = {}
    for s in seq:
        uid = s["uid"]
        folder = dirname(uid)
        p = folder / "record.json"
        x = st.read(p)
        check(
            x["version"] == h and x["input"] == s and set(x["cases"]) == {"0", "1"},
            "Changed case",
        )
        seen[uid] = st.sha(p)
        for t in (0, 1):
            case = x["cases"][str(t)]
            check(
                set(case["rows"]) == set(case["meta"]["actions"]) == set(b.KINDS),
                "Incomplete row",
            )
            metadata[uid + "_" + str(t)] = case["meta"]
            priorrow = prior[uid, t, "111"]
            for k in b.KINDS:
                a = label(t, k)
                item = reg.take(
                    b.NAME,
                    "welt",
                    s["corpus"],
                    uid,
                    a,
                    s["text"],
                    folder / (a + ".wav"),
                    case["rows"][k],
                    seed=s["seed"],
                    carrier=t,
                    shape=k,
                    command=priorrow["command"],
                    voiced=priorrow["voiced"],
                )
                check(item["frames"] == priorrow["frames"], "Clock changed")
                if k in b.END:
                    check(item["sha256"] == prior[uid, t, b.END[k]]["sha256"], "Old hash changed")
                items.append(item)
    known = {
        r["sha256"]
        for name in ("ref", "holdout")
        for r in (
            st.read(reg.REFS) if name == "ref" else st.read(st.DOCS / "holdout.json")["rows"]
        )
    }
    unique = {r["sha256"] for r in items}
    check(
        not unique & known and len(items) == len({r["id"] for r in items}) == b.CELL_COUNT,
        "Unexpected manifest",
    )
    check(version() == h, "Input changed")
    out = dict(rows=items, records=seen, metadata=metadata, version=h, anchors=st.sha(reg.REFS))
    if writing:
        st.save(b.MANIFEST, out)
    check(st.read(b.MANIFEST) == out, "Manifest changed")
    print("Ready", len(items), len(unique), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=("record", "run", "verify", "probe", "acoustics"))
    parser.add_argument("--workers", type=int, default=2)
    a = parser.parse_args()
    clean()
    if a.task == "probe":
        refs, seq, prior = material()
        print("Implementation check", seq[0]["uid"], flush=True)
        z = render(source.speakers_pair(), seq[0], refs, prior, True)
        for t, y in z.items():
            print(
                t,
                y["meta"]["roundtrip"],
                {k: round(i["gain_db"], 3) for k, i in y["meta"]["actions"].items()},
            )
        return
    h = version(a.task == "record")
    if a.task == "record":
        print(h)
        return
    if a.task == "run":
        _, seq, _ = material()
        w = a.workers
        check(
            1 <= w <= 4
            and sum(stream(worker, [(seq[i::w], h) for i in range(w)], w)) == len(seq),
            "Unfinished",
        )
    finish(h, a.task == "run")
    if a.task == "acoustics":
        signals = dict(
            stream(acoustic.point, acoustic.samples(st.read(b.MANIFEST)["rows"]), a.workers)
        )
        st.save(
            b.SIGNAL,
            dict(
                source=st.sha(b.MANIFEST), code=st.sha(st.HERE / "acoustic.py"), signals=signals
            ),
        )
        print("Acoustic rows", len(signals))
    clean()


if __name__ == "__main__":
    main()
