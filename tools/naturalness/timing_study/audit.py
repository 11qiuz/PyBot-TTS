"""Independent from effect aggregation. Recompute endpoint and attribution statistics."""

import argparse
import csv
from itertools import product
import numpy as np
from . import base as b, score, listening, waveform, verify_timing as portable
from .base import check
from ..similarity_study import (
    study as st,
    stats,
    observations as ob,
    registry as reg,
    verify_bundle,
)


def files():
    check(st.sha(b.PRIOR) == b.PIN, "Wrong parent")
    prev = verify_bundle.archive(b.PREV_ARCHIVE, b.ARCHIVE_DIGEST)
    check(
        portable.PREVIOUS == b.ARCHIVE_DIGEST and portable.PARENT_STAGE == b.PIN,
        "Different parent",
    )
    entries = {}
    for name in ("timing", "listening", "score", "signal"):
        d = st.read(b.DOC / (name + "-lock.json"))
        check(st.token(d["inputs"]) == d["version"], name)
        for k, h in d["inputs"].items():
            check(k not in entries or entries[k] == h, "Conflicting inputs")
            entries[k] = h
    for k, h in entries.items():
        check(st.sha(st.checked(st.WORK, k)) == h, k)
    initial = st.read(b.DOC / "attempts/listening-lock.json")
    original = b.DOC / "attempts/listening.py.txt"
    check(initial["version"] == st.token(initial["inputs"]), "Alternate registration")
    for k, h in initial["inputs"].items():
        p = original if k == st.rel(b.HERE / "listening.py") else st.checked(st.WORK, k)
        check(st.sha(p) == h, p)
    changed = original.read_text(encoding="utf8").replace(", registry as reg", "")
    check(
        changed == (b.HERE / "listening.py").read_text(encoding="utf8"),
        "Listening design changed",
    )
    listening.group("verify")
    return dict(prior=prev, locks=len(entries))


def reference(x, centroid):
    p = x @ centroid
    u = np.asarray([x[j] @ x[k] for j in range(len(x)) for k in range(j)])
    return p, u


def f0_checks(rows):
    medians = {}
    for t in (0, 1):
        home = {r["uid"]: r for r in rows if r["shape"] == "000" and r["carrier"] == t}
        observed = []
        for k in b.KINDS:
            selected = [r for r in rows if r["shape"] == k and r["carrier"] == t]
            hz = [abs(12 * np.log2(r["f50"] / home[r["uid"]]["f50"])) for r in selected]
            level = [abs(r["rms_db"] - home[r["uid"]]["rms_db"]) for r in selected]
            observed.append((np.median(hz), np.median(level)))
        peak = np.max(observed, axis=0)
        medians[str(t)] = dict(f0_st=float(peak[0]), level_db=float(peak[1]))
    return medians


def run():
    anchors = files()
    version = score.versions(offline=False)
    seq = score.rows()
    vec, words = score.load(seq, version)
    full = st.read(score.RAW)
    rows = full["data"]
    source = st.read(b.MANIFEST)
    formed = st.read(b.SIGNAL)
    summary = st.read(b.DATA / "summary.json")
    check(
        version == summary["version"] == full["version"]
        and st.sha(score.RAW) == summary["source"],
        "Summary inputs",
    )
    check(summary["code"] == st.sha(b.HERE / "effects.py"), "Summary implementation")
    check(len(rows) == 704 and len(words) == 616 and len(vec) == 640, "Unique input count")
    from .aggregate import original_order

    check(
        ob.table(original_order(rows)) == (b.DATA / "utterances.csv").read_bytes(),
        "Transcript table",
    )
    for r, h in zip(rows, source["rows"], strict=True):
        check(all(r[k] == v for k, v in h.items()), r["id"])
        check(words[r["sha256"]] == r["prediction"], r["id"])
        check(all(r[k] == v for k, v in formed["signals"][r["sha256"]].items()), r["id"])
    refs = st.read(reg.REFS)
    centers = {}
    for m, a in product(ob.MODELS, ("ind", "prompt")):
        xx = [vec[x["sha256"]][m] for x in refs if x["sp"] == "welt" and x["arm"] == a]
        check(len(xx) == 12, "Balance")
        y = sum(xx)
        centers[m, a] = y / np.linalg.norm(y)
    err = []

    def test(x, y):
        err.append(float(np.max(np.abs(np.asarray(x) - np.asarray(y)))))

    signals = set()
    prior = {(x["uid"], x["carrier"], x["shape"]): x for x in st.read(score.PREVIOUS)["rows"]}
    for t in (0, 1):
        basis = {}
        for k in b.KINDS:
            z = sorted(
                (r for r in rows if r["shape"] == k and r["carrier"] == t), key=lambda r: r["uid"]
            )
            check(len(z) == 22 and sum(r["n"] for r in z) == 300, k)
            state = summary["groups"][str(t) + "." + k]
            check(state["cer"] == stats.cer(z), k)
            if k in b.END:
                for r in z:
                    old = prior[r["uid"], t, b.END[k]]
                    check(r["sha256"] == old["sha256"], "Reproduction")
                    signals.add(r["sha256"])
            electric = {}
            for m in ob.MODELS:
                x = np.stack([vec[r["sha256"]][m] for r in z])
                p, q = reference(x, centers[m, "ind"])
                test(p, [r[m + "_ind"] for r in z])
                test(p.mean(), state[m]["ind"]["mean"])
                test(np.mean(q), state[m]["pairs"]["mean"])
                test(np.quantile(q, 0.05), state[m]["pairs"]["p05"])
                test(x @ centers[m, "prompt"], [r[m + "_prompt"] for r in z])
                electric[m + "_ind"] = -p
            electric["cer"] = np.array([r["edits"] for r in z]) * 22 / 3.0
            basis[int(k, 2) if k in b.MASKS else k] = electric
        for metric in basis[0]:

            def f(k):
                return basis[k][metric]

            v = summary["terms"][f"{t}.{metric}"]
            for k in (*b.MASKS[1:], *b.EXTRA):
                key = int(k, 2) if k in b.MASKS else k
                test(np.mean(f(key) - f(0)), v[k]["delta"])
            test(np.mean(f("rim_inside") - f("rim_edge")), v["matched_IE"]["delta"])
            test(np.mean(f("core_inside") - f("core_rime")), v["matched_IL"]["delta"])
            # Mobius inversion, split each interaction dividend equally among its members.
            dividends = {}
            for mask in range(8):
                dividends[mask] = f(mask) - sum(
                    dividends[n] for n in range(mask) if n & mask == n
                )
            for name, bit in zip("BCI", (4, 2, 1), strict=True):
                phi = sum(x / i.bit_count() for i, x in dividends.items() if i & bit)
                test(np.mean(phi), v[name]["delta"])
            check(abs(sum(v[j]["delta"] for j in "BCI") - v["111"]["delta"]) < 1e-9, metric)
    check(len(signals) == 88 and max(err) < 1e-10, "Recalculation")
    controls = source["metadata"]
    check(
        len(controls) == 44
        and all(
            x["roundtrip"]["reencoded"] == x["roundtrip"]["restored"] for x in controls.values()
        ),
        "Recovery mismatch",
    )
    for u, h in source["records"].items():
        file = b.CACHE / "renders" / u / "record.json"
        check(st.sha(file) == h, u)
        for t, y in st.read(file)["cases"].items():
            check(y["meta"] == controls[u + "_" + t], u)
            for k, z in y["rows"].items():
                check(
                    next(
                        r["sha256"]
                        for r in rows
                        if r["uid"] == u and str(r["carrier"]) == t and r["shape"] == k
                    )
                    == z,
                    "Case changed",
                )
    with (b.DATA / "waveform.csv").open(encoding="utf-8-sig", newline="") as file:
        observed = list(csv.DictReader(file))
    check(len(observed) == 704, "Waveform coverage")
    index = {(r["uid"], str(r["carrier"]), r["shape"]): r["sha256"] for r in rows}
    for row in observed:
        check(
            index.pop((row["uid"], row["carrier"], row["shape"])) == row["sha256"],
            "Waveform mapping",
        )
    check(
        len(index) == 0 and st.read(b.DATA / "waveform.json")["version"] == waveform.version(),
        "Signal version",
    )
    return dict(
        **anchors,
        code=st.sha(b.HERE / "audit.py"),
        grid=len(rows),
        distinct=len(words),
        real=len(vec) - len(words),
        max_median_shift=f0_checks(rows),
        observed_peak=max(x["peak"] for x in rows),
        largest_matched_gap=max(
            abs(x["actions"][left]["gain_db"] - x["actions"][right]["gain_db"])
            for x in controls.values()
            for left, right in (("rim_edge", "rim_inside"), ("core_inside", "core_rime"))
        ),
        reproductions=len(signals),
        restorations=sum(
            x["roundtrip"]["original"] == x["roundtrip"]["restored"] for x in controls.values()
        ),
        largest_shape_error=max(
            q["error"] for x in controls.values() for q in x["actions"].values()
        ),
        recalculated=len(err),
        max_error=max(err),
        summary=st.sha(b.DATA / "summary.json"),
        signal=st.sha(b.DATA / "waveform.json"),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=("check", "write", "verify"))
    task = p.parse_args().task
    out = run()
    path = b.DOC / "audit.json"
    if task == "write":
        st.save(path, out)
    if task != "check":
        check(st.read(path) == out, "Audit changed")
    print(out)
