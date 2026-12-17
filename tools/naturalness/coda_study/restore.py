"""W81b. Restore excitation only, power only, or both at a cut word ending."""

from __future__ import annotations
from collections import defaultdict
import numpy as np
from ..articulation_study import invariance, validation
from ..c0_dynamics import excitation as xc
from ..c0_dynamics.corpus import read
from ..c0_dynamics.public import pcm_hash
from ..harmonic_study import performance as pf
from ..source_study import ear, rests
from ..segment_study import material as ma, exchange, meters, low, vowel
from . import study as st, panel, trail, gate, extend

NAME = "restore"
INDEX = st.DOCS / (NAME + ".json")
DEPS = (*gate.DEPS, NAME, "extend")
ARMS = {"base": (0, 0), "period": (1, 0), "level": (0, 6), "both": (1, 6)}
FIELDS = (
    "at_cut",
    "cut_db",
    "rime_db",
    "end_db",
    "detected_ms",
    "active_ms",
    "center_ms",
    "motion",
    "arc",
    "ie_motion",
)
CASES = tuple(
    (s, u)
    for s, u in trail.CASES
    if u.startswith(("t_", "low_", "hold_", "line_", "solo_", "pause_", "word_"))
)


def tag(record=False):
    if gate.tag() != read(gate.INDEX)["version"]:
        raise ValueError("Changed gate")
    return st.lock(
        NAME,
        DEPS,
        record,
        (
            ma.INDEX,
            low.INDEX,
            gate.INDEX,
            ear.LIB,
            invariance.INDEX,
            validation.INDEX,
            vowel.INDEX,
        ),
    )


def route(z, k, meta, stage):
    d = z.data
    item = z.current.item
    if stage == "r52":
        item = pf.time(xc.prepare(z.fields["r52"], int(d["seed"])), d["r52grid"])
    elif stage != "moving":
        raise ValueError("Not a recorded stage")
    c = z.fields["pre"]
    p = extend.mapping(d["dt"], d["revoiced"], None if stage == "r52" else d["scale"])
    if not np.array_equal(c.voiced[p], item.src.control.voiced):
        raise ValueError("Gate projection")
    return item, extend.locate(item, k, meta, p, c.f0_hz)


def measure(item, y, tail, k, center):
    d = meters.measure(item, y, k, center)
    d["ie_motion"] = vowel.measure(y, item.spans[k])["ie_motion"]
    if tail is not None:
        vals = rests.frame_rms(y, len(item.src.control.voiced))[tail.frames]
        d["cut_db"] = float(meters.db(np.mean((vals / meters.playlist.active(y)) ** 2)))
        d["at_cut"] = float(meters.repeat(y, tail.frames, tail.pitch).mean())
    else:
        d["cut_db"] = d["at_cut"] = None
    return {k: d[k] for k in FIELDS}


def test(sp, u):
    z, row = trail.data(sp, u)
    k = row["index"]
    mt = gate.fetch(sp, u)
    out = {}
    hashes = {}
    for name in ("r52", "moving"):
        base, tail = route(z, k, mt, name)
        obs = {}
        for key, (amount, level) in ARMS.items():
            cur = extend.recover(base, tail, amount=amount, gain=level)
            if cur.spans is not base.spans or cur.src.seed != base.src.seed:
                raise ValueError("Timing or seed changed")
            if cur is base and key != "base":
                obs[key] = obs["base"]
                hashes[name + "_" + key] = hashes[name + "_base"]
                continue
            y = exchange.render(cur.src, int(name != "r52"))
            h = pcm_hash(y)
            hashes[name + "_" + key] = h
            if key == "base" and h != mt["r52" if name == "r52" else "pcm"]:
                raise ValueError("Changed anchor")
            obs[key] = measure(cur, y, tail, k, mt["center"])
        out[name] = dict(ms=0 if tail is None else 5 * len(tail.frames), arms=obs)
    pos = z.data["grid"]
    return dict(
        pcm=hashes,
        items=out,
        rime=z.words[k]["rime"],
        tail=z.words[k]["tail"],
        end=bool(k + 1 == len(pos) or pos[k + 1, 0] - pos[k, 2] > 4),
    )


def metrics(group):
    out = {}
    for stage in ("r52", "moving"):
        z = [q["items"][stage] for q in group]
        ids = [d for d in z if d["ms"] > 0]
        arm = {}
        for k in FIELDS:
            x = np.array([[r["arms"][a][k] for a in ARMS] for r in ids])
            if len(x) == 0:
                continue
            b, p, raised, t = x.T
            arm[k] = dict(
                mean=x.mean(0).tolist(),
                period=float((p - b).mean()),
                level=float((raised - b).mean()),
                combined=float((t - b).mean()),
                interaction=float((t + b - p - raised).mean()),
                positive=int((p > b).sum()),
            )
        out[stage] = dict(
            changed=len(ids),
            total=len(z),
            extension=float(np.mean([q["ms"] for q in z])),
            measurements=arm,
        )
    return out


def summary(rows):
    groups = defaultdict(list)
    for k, r in trail.layout(rows):
        groups[k].append(r)
    return dict(
        arms=list(ARMS), fields=list(FIELDS), groups={k: metrics(g) for k, g in groups.items()}
    )


def show(q):
    for k in ("welt_cards", "welt_end", "welt_mid", "welt_all", "huo_all", "zhuang_all"):
        for stage, d in q["groups"][k].items():
            print(
                k,
                stage,
                d["changed"],
                d["total"],
                [round(x["combined"], 3) for x in d["measurements"].values()],
            )


if __name__ == "__main__":
    panel.main(NAME, tag, CASES, test, summary, show)
