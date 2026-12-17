"""Collect three fixed curves from training summaries alone."""

import argparse
import numpy as np
from ..c0_dynamics.control import pack
from ..c0_dynamics.corpus import read, fingerprint
from . import study as st, bias_audit as audit, supervision, flow, calibration as cal

NAME = "response_fit"


def tag(record=False):
    return st.lock(
        NAME,
        (
            "calibration",
            "response_fit",
            "supervision",
            "flow",
            "facets",
            "performance",
            "gesture",
            "mixture",
        ),
        record,
        (flow.WEIGHTS, st.DOCS / "bias_audit.json", st.DOCS / "bias_audit-lock.json"),
    )


def train(token, check):
    report = read(st.DOCS / "bias_audit.json")
    if report["version"] != audit.tag():
        raise ValueError("Bad response audit")
    entries = {}
    splits = {}
    for r in supervision.train():
        uid = r["uid"]
        p = st.CACHE / audit.NAME / (uid + ".json")
        if fingerprint(p) != report["cases"][uid]:
            raise ValueError("Response source changed")
        z = read(p)
        if (
            z["part"] not in ("enroll", "more")
            or z["uid"] != uid
            or z["version"] != report["version"]
        ):
            raise ValueError("Unacceptable input")
        entries[uid] = z["mean"]
        splits[uid] = z["part"]
    if len(entries) != 36:
        raise ValueError("Incomplete response set")
    out = {}
    for j, subset in enumerate((set(splits), {k for k, v in splits.items() if v == "more"})):
        ids = [k for k in entries if k in subset]
        prefix = "more_" if j else ""
        for key in ("command", "recorded", "rendered", "system"):
            out[prefix + key] = np.mean([entries[i][key] for i in ids], axis=0)
        if not np.allclose(
            out[prefix + "rendered"] + out[prefix + "system"], out[prefix + "recorded"]
        ):
            raise ValueError("Incomplete response")
    if not np.array_equal(out["command"], flow.load()["mean"]):
        raise ValueError("Changed average")
    if not check and not cal.FILE.exists():
        pack(cal.FILE, **out)
    model = cal.load()
    if set(out) != set(model) or any(not np.array_equal(out[k], model[k]) for k in out):
        raise ValueError("Response model changed")
    st.preserve(
        st.DOCS / (NAME + ".json"),
        dict(
            version=token,
            rows=splits,
            sha256=fingerprint(cal.FILE),
            model={k: v.tolist() for k, v in model.items()},
        ),
    )
    print("trained", len(entries))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("record", "verify", "fit", "check"))
    a = p.parse_args()
    t = tag(a.task == "record")
    print(t, flush=True)
    if a.task in ("fit", "check"):
        train(t, a.task == "check")
