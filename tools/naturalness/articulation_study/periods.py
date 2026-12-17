"""W70e. Reopen only the voiced part of ian/ie which R5.1's weak-run decision removed."""

from __future__ import annotations
import numpy as np
from ..c0_dynamics.public import pcm_hash, FIELDS
from ..c0_dynamics.control import validate
from ..c0_dynamics.corpus import read
from . import capture, panel, clocks, study as st, mapping, trace, meter

NAME = "periods"
DEPS = (*capture.DEPS, NAME)
STEPS = (0, 79, 163, 419)
ARMS = ("base", "noisy", "soft", "open")


def tag(record=False):
    if capture.tag() != read(capture.INDEX)["version"]:
        raise ValueError("Capture changed")
    return st.lock(NAME, DEPS, record, (*mapping.inputs(), capture.INDEX))


def repair(ctrl, meta, pick, kind):
    if kind not in ARMS:
        raise ValueError(kind)
    c = ctrl.copy()
    mask = meta["before_voiced"] & ~c.voiced & pick
    if kind == "base" or not np.any(mask):
        return c
    c.voiced[mask] = True
    c.f0_hz[mask] = meta["before_f0_hz"][mask]
    ap = meta["before_bap"][mask]
    if kind == "noisy":
        c.bap[mask] = 1.0
    elif kind == "open":
        c.bap[mask] = ap
    else:
        # One half of the original quadratic periodic fraction.
        c.bap[mask] = np.sqrt(0.5 + 0.5 * ap**2)
    for f in FIELDS:
        if not np.array_equal(getattr(c, f)[~mask], getattr(ctrl, f)[~mask]):
            raise ValueError("Nonlocal change")
    if not np.array_equal(c.log_env, ctrl.log_env):
        raise ValueError("Level or shape changed")
    return validate(c)


def observe(y, q):
    feat = meter.observe(y, q)
    z = meter.score(feat, trace.data()["models"])
    return {k: z[k] for k in trace.MODES}


def test(sp, uid):
    key = st.key(sp, uid)
    original = mapping.prior()["pcm"][key]
    if not original:
        return dict(pcm={}, items=[])
    ctrl, d = capture.load(sp, uid)
    c = ctrl["pre"]
    items = []
    chosen = np.zeros_like(c.voiced)
    lost = d["before_voiced"] & ~c.voiced
    for i, w in enumerate(mapping.measurements(sp, uid)):
        if w["rime"] not in ("ian", "ie"):
            continue
        a, m, b = d["grid"][i]
        chosen[m:b] = True
        items.append(
            dict(
                rime=w["rime"],
                name=w["hanzi"],
                index=i,
                lost=int(lost[m:b].sum()),
                scores={k: [] for k in ARMS},
            )
        )
    pcm = {}
    candidates = {kind: repair(c, d, chosen, kind) for kind in ARMS}
    for j in STEPS:
        seed = int(d["seed"]) + j
        for kind, ctrl in candidates.items():
            if kind != "base" and not np.any(lost & chosen):
                pcm[kind + "_" + str(j)] = pcm["base_" + str(j)]
                for row in items:
                    row["scores"][kind].append(row["scores"]["base"][-1])
                continue
            y = capture.wave(ctrl, seed)
            sign = pcm_hash(y)
            if kind == "base" and j == 0 and sign != original["pre"]:
                raise ValueError("Reproduction failed")
            pcm[kind + "_" + str(j)] = sign
            for row in items:
                row["scores"][kind].append(observe(y, d["grid"][row["index"]]))
    return dict(pcm=pcm, items=items)


def summary(rows):
    groups = {}
    for sp in st.SP:
        items = [q for r in rows if r["sp"] == sp and r["uid"] != clocks.ORIG for q in r["items"]]
        has = np.array([q["lost"] > 0 for q in items])
        yes = np.array([q["rime"] == "ian" for q in items])
        out = {}
        for arm in ARMS:
            values = np.array(
                [[[z[k] for k in trace.MODES] for z in q["scores"][arm]] for q in items]
            )
            d = values[yes].mean(axis=0) - values[~yes].mean(axis=0)
            marked = values[yes & has]
            out[arm] = dict(
                contrast=d.mean(axis=0).tolist(),
                seeds=d.tolist(),
                affected=marked.mean(axis=0).tolist() if len(marked) else [],
            )
        groups[sp] = dict(counts=[int((has & yes).sum()), int((has & ~yes).sum())], arms=out)
    return dict(groups=groups, modes=trace.MODES)


def show(q):
    for sp, g in q["groups"].items():
        print(sp, g["counts"], *[np.round(v["contrast"], 3) for v in g["arms"].values()])


if __name__ == "__main__":
    panel.main(NAME, tag, clocks.CASES, test, summary, show)
