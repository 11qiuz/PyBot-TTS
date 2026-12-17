"""W7. One perceived rime ambiguity, two factual checks and isolated counterfactuals."""

from __future__ import annotations
from dataclasses import replace
from copy import deepcopy
import argparse
import numpy as np
from ..c0_dynamics.control import HOP, clean
from ..c0_dynamics.corpus import BANK, save, read
from ..c0_dynamics.render import speech
from ..c0_dynamics.public import pcm_hash
from ..zh_p9_trajectory import mel_dct_to_log_env
from ..zh_p9_trajectory_index import unpack, Voice
from . import corpus, body, reader, lingual, source, retime, playlist

N = 513
F = np.linspace(0, 12000, N)
GRID = np.arange(190, 3120, 121)
FILTER = np.exp(-0.5 * ((F[:, None] - GRID[None, :]) / 71) ** 2)
FILTER /= FILTER.sum(0)


def positions(units):
    n = units[:, 1] - units[:, 0]
    return units[:, 0, None] + np.floor(n[:, None] * np.linspace(0.18, 0.66, 8)).astype(int)


def features(a, units):
    x = a[positions(units)].mean(1) @ FILTER
    return x - x.mean(1, keepdims=True)


def bank(key):
    if key not in ("bz", "male"):
        raise ValueError(key)
    v = Voice(BANK / key)
    t = v.tokens
    z = t[
        (t["onset"] != "t")
        & np.isin(t["final"], ["ong", "eng"])
        & (t["end"] - t["start"] - t["split"] >= 8)
        & (t["voiced"] > 0.18)
    ]
    units = np.column_stack([z["start"] + z["split"], z["end"]])
    i = positions(units)
    med = unpack(v.frames[i.ravel()])[:, 8:].reshape(len(units), 8, -1).mean(1)
    x = mel_dct_to_log_env(med) @ FILTER
    return (
        x - x.mean(1, keepdims=True),
        z["final"] == "ong",
        (z["uid"] // 10000 if key == "male" else z["uid"] % 5),
    )


def fit(x, y):
    a, b = x[y], x[~y]
    d = a.mean(0) - b.mean(0)
    m = (a.mean(0) + b.mean(0)) / 2
    w = np.linalg.solve(
        np.cov((x - np.where(y, 1, -1)[:, None] * d / 2).T) + 0.035 * np.eye(len(d)), d
    )
    w /= d @ w

    def score(x):
        return (x - m) @ w

    return score


def discriminants(obs, key):
    x, y, s = bank(key)
    score = fit(x, y)
    cv = []
    for j in np.unique(s):
        hit = s == j
        test = fit(x[~hit], y[~hit])(x[hit]) > 0
        ok = test == y[hit]
        recall = [float(ok[y[hit] == k].mean()) for k in (False, True)]
        cv.append(
            dict(
                group=int(j),
                hits=float(np.mean(ok)),
                recall=recall,
                balanced=float(np.mean(recall)),
            )
        )
    return dict(
        n=len(y),
        ong=int(y.sum()),
        cv=cv,
        deciles={
            k: np.quantile(score(x[y == v]), [0.1, 0.5, 0.9]).tolist()
            for v, k in enumerate(("eng", "ong"))
        },
        readings={label: float(score(row)[0]) for label, row in obs.items()},
    )


def source_plans(plan):
    from pybot_cyber_larynx import _dialogue_plan as flow, _reading as reading

    p = reader.reader().planner
    for key in ("raw", "head"):
        words = deepcopy(plan.units)
        w = words[14]
        s = w["join"]
        if key == "head":
            w["join"] = replace(s, tail=s.head, kind="change")

        class Frozen:
            v = p.path.v

            def route(self, group, opt):
                return [x["join"] for x in group]

        z = flow.articulate(Frozen(), words, 0.93, p=reading._SELECTION)
        flow.transfer(p.events, z, reading._CONFIG)
        c = z.control
        c.n_samples = HOP * len(c.voiced)
        if key == "raw" and not np.array_equal(c.log_env, plan.control.log_env):
            raise ValueError("Changed source planner")
        yield key, z


def crop(signal, start, stop):
    return signal[HOP * max(0, start) : HOP * stop].copy()


def run(check):
    r = corpus.rows("probe", "welt")[3]
    s = r["seed"]
    c = corpus.load(r, True)
    native = reader.load(r, True)
    p = reader.reader().planner
    u = p.plan(r["text"])
    w = u.units[14]
    t = p.path.v.tokens
    if w["pinyin"] != "tong2":
        raise ValueError("Changed pronunciation")
    a, b = t[w["join"].head], t[w["join"].tail]
    obs = {}
    audio = []
    shots = {}

    def record(label, ctrl, span):
        obs[label] = features(ctrl.log_env, np.asarray([span[14][1:]]))
        shots[label] = list(map(int, span[14]))

    def listen(name, sp, waves):
        data = playlist.publish(
            corpus.DEST,
            name,
            list(waves),
            list(waves.values()),
            sp=sp,
            uid=r["uid"],
            text="愿意同我分享一下吗",
            kind="synthesized excerpts",
            only_check=check,
        )
        audio.append(data)

    waves = {}
    for key, z in source_plans(u):
        record(key, z.control, z.spans)
        waves[key] = crop(speech(z.control, s), z.spans[12][0] - 10, len(z.control.voiced))
    listen("11-Rime", "bz", waves)
    words, spans = lingual.load(r)
    if words != lingual.summary(u):
        raise ValueError("Wrong timeline")
    record("native", native, lingual.spans(native, u))
    record("base", c, spans)
    waves = {}
    for label in ("w3", "restore", "long"):
        scale = lingual.base_clock(c)
        _, m, k = spans[14]
        if label != "w3":
            scale[m:k] = 1.0 if label == "restore" else 1.4
        q = retime.apply(c, scale)
        pos = lingual.project(spans, c, scale)
        record(label, q, pos)
        y = source.render(body.excitation(q, s, "welt")).normalized
        if label == "w3" and pcm_hash(y) != pcm_hash(body.infer(c, s, "welt")):
            raise ValueError("Changed W3")
        waves[label] = crop(y, pos[12, 0] - 10, len(q.voiced))
    listen("12-Length", "welt", waves)
    d = dict(
        pinyin=w["pinyin"],
        donors=[
            dict(character=str(row["hanzi"]), rime=str(row["final"]), tone=int(row["tone"]))
            for row in (a, b)
        ],
        spans=shots,
        audio=audio,
    )
    for k in ("male", "bz"):
        d[k] = discriminants(obs, k)
        print(k, d[k]["readings"])
    path = corpus.DOCS / "rime-case.json"
    if not check and not path.exists():
        save(path, d)
    if read(path) != d:
        raise ValueError("Changed case")
    clean()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    run(p.parse_args().check)
