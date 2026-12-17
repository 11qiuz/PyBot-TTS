"""Restore the model coordinate when verifying the frozen per-model scores."""

import csv
from inspect import getsource
from unittest.mock import patch
from . import physical as original
from .physical import b, ck, st, score, ob, check, MEASURES


def setup():
    h = ck.version(offline=False)
    src = st.read(ck.RAW)
    check(
        src["version"] == h
        and src["source"] == st.sha(ck.FILE)
        and src["groups"] == {k: st.sha(ck.receipt(k)) for k in ob.judge.GROUPS},
        "Changed score",
    )
    check(ob.table(src["data"]) == (b.DATA / "physical-new.csv").read_bytes(), "Changed table")
    inputs = ck.inputs()
    with ck.destination():
        vec, words = score.load(inputs, h)
    _, centers = ob.targets(inputs, vec)
    original = st.read(score.RAW)["data"]
    pre = {
        (r["uid"], r["carrier"], r["shape"]): dict(r)
        for r in original
        if r["shape"] in ("000", *ck.TREATMENTS)
    }
    incoming = {(r["uid"], r["carrier"]): dict(r) for r in src["data"]}
    with (b.DATA / "waveform.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            k = (row["uid"], int(row["carrier"]), row["shape"])
            if k in pre:
                check(pre[k]["sha256"] == row["sha256"], "Original file changed")
                pre[k].update({s: float(row[s]) for s in MEASURES})
    signal = st.read(ck.SOUND)
    current = st.read(ck.FILE)
    previous = st.read(b.MANIFEST)
    for (u, t, key), r in pre.items():
        r["gain_db"] = previous["metadata"][u + "_" + str(t)]["actions"][key]["gain_db"]
        r["coefficient"] = 1.0 if key != "000" else 0.0
    for q in signal["measured"]:
        u, t = q["uid"], q["carrier"]
        z = incoming[u, t]
        code = z["sha256"]
        check(q["sha256"] == code and z["prediction"] == words[code], "Missing measurement")
        check(
            all(
                abs(float(vec[code][m] @ centers["welt", j, m]) - z[m + "_" + j]) < 1e-12
                for m in ob.MODELS
                for j in ("ind", "prompt")
            ),
            "Embedding mismatch",
        )
        z.update({k: q[k] for k in MEASURES})
        meta = current["metadata"][u + "_" + str(t)]
        z["gain_db"] = z["coefficient"] * meta["base_dose"]
        ref = pre[u, t, z["shape"]]
        check(abs(ref["gain_db"] - meta["base_dose"]) < 1e-10, "Unexpected dose")
        for k, v in zip(ck.TREATMENTS, ("edge", "inside"), strict=True):
            check(abs(pre[u, t, k]["hellinger40"] - meta[v]) < 1e-12, "Wrong reference")
    check(len(pre) == 132 and len(incoming) == 44, "Coverage")
    return pre, incoming, h


def verify_correction():
    before = getsource(original.setup)
    key = 'centers["welt", j]'
    check(
        before.count(key) == 1
        and before.replace(key, 'centers["welt", j, m]') == getsource(setup),
        "Only restoring the missing speaker model coordinate is allowed",
    )


def main():
    verify_correction()
    with patch.object(original, "setup", setup):
        original.run()


if __name__ == "__main__":
    main()
