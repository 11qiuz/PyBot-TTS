"""Read-only test of how much the two R5.2 front doors actually differ."""

from __future__ import annotations
import numpy as np
import soundfile as sf
from . import study as st, observations as ob, registry as reg, stats


def compare(x, y):
    if x.shape != y.shape or x.ndim != 1 or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Incompatible waveform")
    a = x * (2**23)
    b = y * (2**23)
    if not np.array_equal(np.rint(a), a) or not np.array_equal(np.rint(b), b):
        raise ValueError("Input is not PCM24")
    d = a - b
    if not np.any(d):
        raise ValueError("Expected the two distinct registered encodings")
    return dict(
        count=len(x),
        changed=int(np.count_nonzero(d)),
        peak_lsb=int(np.max(abs(d))),
        rms_lsb=float(np.mean(d**2) ** 0.5),
        ratio_db=float(10 * np.log10((a @ a) / (d @ d))),
    )


def signal(r):
    p = reg.verify(r)
    if sf.info(p).subtype != "PCM_24":
        raise ValueError("Encoding change")
    return sf.read(p, dtype="float64")[0]


def main():
    a, b = (st.CACHE / "measures" / (name + ".json") for name in ("main", "enrollment"))
    before = st.read(a)["data"]
    after = st.read(b)["data"]
    rows = []
    checks = {}
    for arm in ("r52", "read"):
        checks["built_" + arm] = {
            r["uid"]: r for r in before if r["target"] == "welt" and r["arm"] == arm
        }
        checks["generic_" + arm] = {
            r["uid"]: r for r in after if r["source_id"] == "native12" and r["method"] == arm
        }
    uids = sorted(checks["built_r52"])
    if len(uids) != 162 or any(sorted(x) != uids for x in checks.values()):
        raise ValueError("Missing version")
    for u in uids:
        x = checks["built_r52"][u]
        y = checks["generic_r52"][u]
        if any(len({v[u][k] for v in checks.values()}) != 1 for k in ("text", "n", "seed")):
            raise ValueError("Unmatched audience")
        rows.append(
            dict(
                uid=u,
                n=x["n"],
                first=x["sha256"],
                second=y["sha256"],
                **compare(signal(x), signal(y)),
                transcript_change=int(x["prediction"] != y["prediction"]),
                edit_change=y["edits"] - x["edits"],
                **{m + "_ind_delta": y[m + "_ind"] - x[m + "_ind"] for m in ob.MODELS},
            )
        )
    peak = max(r["peak_lsb"] for r in rows)
    if peak != 1:
        raise ValueError("Not the pinned near-identical pair")
    report = dict(
        n=len(rows),
        chars=sum(r["n"] for r in rows),
        peak=peak,
        count=sum(r["count"] for r in rows),
        changed=sum(r["changed"] for r in rows),
        ratio_db=stats.stat([r["ratio_db"] for r in rows]),
        per_file=stats.stat([r["changed"] for r in rows]),
        different_text=sum(r["transcript_change"] for r in rows),
        different_count=sum(r["edit_change"] != 0 for r in rows),
        max_ind={m: max(abs(r[m + "_ind_delta"]) for r in rows) for m in ob.MODELS},
        source=[st.sha(a), st.sha(b)],
        code=st.sha(st.HERE / "pcm_check.py"),
    )
    changes = report["changes"] = {}
    for key in ("built_r52", "generic_r52", "built_read", "generic_read"):
        for ref in ("built_r52", "generic_r52"):
            if key != ref:
                changes[key + "-" + ref] = stats.change(
                    [checks[ref][u] for u in uids], [checks[key][u] for u in uids]
                )
    st.store(ob.DOC / "pcm-check.csv", ob.table(rows))
    st.save(ob.DOC / "pcm-check.json", report)
    print(
        "PCM24",
        report["n"],
        report["count"],
        report["changed"],
        report["different_text"],
        report["different_count"],
    )


if __name__ == "__main__":
    main()
