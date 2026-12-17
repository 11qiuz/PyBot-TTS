"""Supplement verification using PCM24 and the frozen vectors, independent of table builder."""

import argparse
import numpy as np
from ..similarity_study import study as st, registry as reg
from . import physical_check as ck, base as b, score, waveform as wf
from .base import check


def distance(x, y, width):
    # Direct formulation with the Bhattacharyya coefficient. No use of the solver.
    a, w = [wf.analyze(wf.windows(q, width)) for q in (x, y)]
    strength = a.sum(1)
    floor = strength.max() * 1e-10
    masses = (a + floor / 48, w + floor / 48)
    p, q = (a0 / a0.sum(1)[:, None] for a0 in masses)
    h2 = np.maximum(0.0, 1 - np.sqrt(p * q).sum(1))
    return float(np.sqrt(h2 @ strength / strength.sum()))


def verify():
    from .physical_summary import verify_correction

    verify_correction()
    model = ck.version(offline=False)
    samples = ck.inputs()
    with ck.destination():
        vec, words = score.load(samples, model)
    original = st.read(score.RAW)
    primary, _ = score.load(score.rows(), original["version"])
    vec.update(primary)
    trial = st.read(ck.FILE)
    obs = st.read(ck.RAW)
    old = {
        (r["uid"], r["carrier"], r["shape"]): r
        for r in original["data"]
        if r["shape"] in ("000", *ck.TREATMENTS)
    }
    new = {(r["uid"], r["carrier"]): r for r in obs["data"]}
    adj = st.read(ck.SOUND)
    wave = {(r["uid"], r["carrier"]): r for r in adj["measured"]}
    rows = st.read(b.DATA / "physical.json")
    check(
        rows["version"] == model == obs["version"] and st.sha(ck.RAW) == rows["source"],
        "Source version",
    )
    check(rows["code"] == st.sha(b.HERE / "physical.py"), "Analysis changed")
    check(len(new) == len(wave) == 44 and len(old) == 132, "Incomplete grid")
    refs = [r["sha256"] for r in st.read(reg.REFS) if r["sp"] == "welt" and r["arm"] == "ind"]
    check(len(refs) == 12, "Wrong independent samples")
    controls = {m: sum(vec[k][m] for k in refs) for m in ck.ju.MODELS}
    corr = []
    max_diff = []

    def item(r):
        code = r["sha256"]
        return [vec[code][m] @ x / np.linalg.norm(x) for m, x in controls.items()] + [
            float(r["edits"])
        ]

    for t in (0, 1):
        native = []
        matched = []
        for u, tc in sorted(new):
            if t != tc:
                continue
            z = new[u, t]
            ref = old[u, t, "000"]
            check(reg.verify(z) and words[z["sha256"]] == z["prediction"], "Transcript")
            check(trial["records"][u] == st.sha(b.CACHE / "actual" / u / "receipt.json"), u)
            pair = [old[u, t, k] for k in ck.TREATMENTS]
            calibrated = [z if x["shape"] == z["shape"] else x for x in pair]
            for out, values in ((native, pair), (matched, calibrated)):
                edge, core = map(item, values)
                out.append((np.array(core) - np.array(edge)) * [1, 1, 1, -22.0 / 3])
            x = wf.read(ref)
            y = wf.read(z)
            for win in (20, 40):
                h = distance(x, y, win * 24)
                corr.append(abs(h - wave[u, t]["hellinger" + str(win)]))
            got = [distance(x, wf.read(r), 960) for r in calibrated]
            max_diff.append(abs(got[0] - got[1]))
            for k in ("control", "physical"):
                check(len(rows["groups"][str(t) + "." + k]) >= 4, k)
        for label, array in (
            ("control", native),
            ("physical", matched),
            ("difference", np.array(matched) - np.array(native)),
        ):
            x = np.array(array)
            for j, key in enumerate(("ecapa_ind", "campp_ind", "wavlm_ind", "cer")):
                want = rows["groups"][str(t) + "." + label][key]["delta"]
                corr.append(abs(float(np.mean(x[:, j])) - want))
                if label == "physical" and j < 3:
                    sign = rows["signs"][str(t) + "." + key]
                    check(
                        (x[:, j] > 1e-10).sum() == sign["positive"]
                        and (x[:, j] < -1e-10).sum() == sign["negative"],
                        "Sign",
                    )
    check(max(corr) < 1e-10 and len(max_diff) == 44, "Contrasts")
    expected = max(x["error"] for x in trial["metadata"].values())
    check(abs(max(max_diff) - expected) < 1e-10, "Recheck dose")
    return dict(
        code=st.sha(b.HERE / "physical_audit.py"),
        correction=st.sha(b.HERE / "physical_summary.py"),
        source=st.sha(ck.FILE),
        results=st.sha(b.DATA / "physical.json"),
        version=model,
        pairs=len(max_diff),
        rechecks=len(corr),
        max_numerical_error=max(corr),
        max_physical_gap=max(max_diff),
        matched=sum(y < 1e-5 for y in max_diff),
        unique_new=len(set(words) - set(primary)),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=("check", "write", "verify"))
    task = p.parse_args().task
    result = verify()
    target = b.DOC / "physical-audit.json"
    if task == "write":
        st.save(target, result)
    if task != "check":
        check(st.read(target) == result, "Independent checks changed")
    print(result)
