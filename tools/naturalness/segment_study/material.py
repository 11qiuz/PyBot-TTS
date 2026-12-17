"""W74a. R5.2 and W51 on one controlled text path, before any hearing intervention."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from contextlib import ExitStack
from functools import lru_cache
import io
import json
from unittest.mock import patch
import numpy as np
from ..c0_dynamics import excitation
from ..c0_dynamics.control import HOP, stream, clean, validate
from ..c0_dynamics.render import speech
from ..c0_dynamics.corpus import read, fingerprint
from ..c0_dynamics.public import FIELDS, pcm_hash
from ..harmonic_study import performance as pf, examples as ex
from ..phrase_study import player
from ..source_study import local, ear
from ..articulation_study import cards, instructions, speak, bend
from . import study as st

NAME = "material"
INDEX = st.DOCS / (NAME + ".json")
DEPS = (NAME,)
TD = cards.TD
EXTRA = (
    ("边", "bian1"),
    ("连", "lian2"),
    ("地", "di4"),
    ("点", "dian3"),
    ("千", "qian1"),
    ("田", "tian2"),
    ("低", "di1"),
    ("蝶", "die2"),
    ("年", "nian2"),
    ("天", "tian1"),
    ("添", "tian1"),
    ("莲", "lian2"),
)
HELD = ("纸上只剩一个{}字。", "这次轮到{}了。", "请你再读一遍{}。", "你写的{}在第几行？")
LINES = (
    "天已经亮了，咱们走吧。",
    "把那张照片贴在右边。",
    "前面这段路有些颠。",
    "他爹明天就回来了。",
)
STEPS = ("native", "aligned", "blend", "pre", "r52", "moving")


def cases():
    for name, t in cards.CASES.items():
        if t["family"] == "t":
            yield name, dict(**t, group="old")
    for group, pattern in (
        ("solo", "{}。"),
        ("pause", "下一个字是，{}。"),
        ("word", "他念的是{}。"),
        ("line", None),
    ):
        for i, (ch, py) in enumerate(TD):
            text = pattern.format(ch) if pattern else LINES[i]
            yield f"{group}_{i}", dict(
                group=group,
                text=text,
                letter=ch,
                expected=py,
                index=sum("\u4e00" <= a <= "\u9fff" for a in text[: text.index(ch)]),
                seed=7221,
            )
    for j, pattern in enumerate(("下一个字是{}。", "{}。")):
        for i, (ch, py) in enumerate(EXTRA):
            yield f"extra_{j}_{i}", dict(
                group="extra",
                text=pattern.format(ch),
                letter=ch,
                expected=py,
                index=(5 if j == 0 else 0),
                seed=7221,
                pin=True,
            )
    for j, pattern in enumerate(HELD):
        for i, (ch, py) in enumerate(TD):
            yield f"hold_{j}_{i}", dict(
                group="hold",
                text=pattern.format(ch),
                letter=ch,
                expected=py,
                index=len(pattern.split("{")[0]),
                seed=7471 + j,
            )


CASES = dict(cases())
DEVELOP = tuple(u for u, e in CASES.items() if e["group"] != "hold")
HELDOUT = tuple(u for u in CASES if u not in DEVELOP)


def tag(record=False):
    if cards.tag() != read(cards.INDEX)["version"]:
        raise ValueError("W72 drift")
    return st.lock(NAME, DEPS, record, (cards.INDEX, local.SOURCE, ear.LIB))


@dataclass(frozen=True)
class Record:
    words: list
    fields: dict
    data: dict

    @property
    def current(self):
        d = self.data
        c = self.fields["moving"]
        z = excitation.Sources(
            c,
            d["h"],
            d["air"],
            excitation.prepare(c, int(d["seed"])).cfg,
            float(d["highpass"]),
            int(d["seed"]),
        )
        return cards.Take(
            self.words, pf.time(z, d["spans"]), (d["free"], d["follow"]), float(d["center"])
        )


def observe(person, sp, u):
    from pybot_cyber_larynx import _connected as core

    row = CASES[u]
    text = row["text"]
    if row.get("pin"):
        text = text.replace(row["letter"], "[读音 " + row["expected"] + "]" + row["letter"])
    p, overrides = speak.compile_line(text)
    controls = {}
    data = {}

    def put(key, c):
        if key in controls:
            raise ValueError("Duplicate extraction")
        controls[key] = c.copy()

    def alignment(result, args, kw):
        put("native", kw["native"])
        put("aligned", result.control)

    def blend(result, args, kw):
        put("blend", result)

    def reflow(result, args, kw):
        put("pre", args[0])
        data.update(dt=args[1].copy(), revoiced=result.voiced.copy())

    def observe_r52(result, args, kw):
        c, _, times = result if sp == "welt" else (result[0][0], result[0][2], result[0][3])
        put("r52", c)
        data["legacy"] = np.asarray(times, int)

    def wrapper(func, callback):
        def around(*a, **kw):
            result = func(*a, **kw)
            callback(result, a, kw)
            return result

        return around

    with ExitStack() as stack:
        owner, key = (
            (player.scripts, "from_text") if sp == "welt" else (player.speakers, "native")
        )
        for src, f, cb in (
            (core, "articulate", alignment),
            (core, "_connect", blend),
            (core, "reflow", reflow),
            (owner, key, observe_r52),
        ):
            stack.enter_context(patch.object(src, f, wrapper(getattr(src, f), cb)))
        plan, changes = person.prepare(p, overrides, row["seed"])
    t = plan.current
    item = t.src
    put("moving", item.control)
    if tuple(controls) != STEPS or bool(changes) != bool(row.get("pin")):
        raise ValueError("Incomplete observation")
    grid = np.array([[w[k] for k in "amb"] for w in plan.plan.words])
    pos = bend.project(data["dt"], data["revoiced"])
    if not np.array_equal(data["revoiced"], controls["pre"].voiced[np.rint(pos).astype(int)]):
        raise ValueError("Reflow timing")
    data.update(
        seed=item.seed,
        highpass=item.highpass,
        center=plan.center,
        h=item.magnitude_h,
        air=item.magnitude_n,
        grid=grid,
        r52grid=np.searchsorted(pos, grid - 0.5),
        spans=plan.spans,
        free=plan.motion[0],
        follow=plan.motion[1],
        scale=getattr(plan.plan.stage, "scale", np.ones(len(data["revoiced"]))),
        text=row["text"],
    )
    return Record(plan.plan.words, controls, data)


def encode(obj):
    f = io.BytesIO()
    d = dict(obj.data, words=json.dumps(obj.words, sort_keys=True))
    for name, c in obj.fields.items():
        d[name + "_n"] = c.n_samples if name in ("r52", "moving") else len(c.voiced) * HOP
        for field in FIELDS:
            d[name + "_" + field] = getattr(c, field)
    uncertain = [k for k, v in d.items() if np.asarray(v).dtype.hasobject]
    if uncertain:
        raise ValueError("Only numerical controls allowed " + str(uncertain))
    np.savez_compressed(f, **d)
    return f.getvalue()


def decode(p):
    from exp_20_pybot_larynx.larynx.synth import LarynxControl

    with np.load(p, allow_pickle=False) as f:
        d = {k: f[k] for k in f.files}
    controls = {}
    for name in STEPS:
        kw = {k: d.pop(name + "_" + k) for k in FIELDS}
        c = LarynxControl(n_samples=int(d.pop(name + "_n")), **kw)
        if name in ("moving", "r52"):
            validate(c)
        controls[name] = c
    return Record(json.loads(str(d.pop("words"))), controls, d)


def file(sp, u):
    if sp not in st.SP or u not in CASES:
        raise ValueError("Unknown text")
    return st.CACHE / NAME / (st.key(sp, u) + ".npz")


@lru_cache(maxsize=1)
def info():
    return read(INDEX)["cases"]


@lru_cache(maxsize=1)
def old():
    return read(cards.INDEX)["cases"]


def load(sp, u):
    path = file(sp, u)
    if fingerprint(path) != info()[st.key(sp, u)]["file"]:
        raise ValueError("Text controls changed")
    return decode(path)


def describe(x, sp, u):
    row = CASES[u]
    k = row["index"]
    d = x.data
    w = x.words[k]
    if (
        row["letter"] != w["hanzi"]
        or str(d["text"]) != row["text"]
        or int(d["seed"]) != row["seed"]
    ):
        raise ValueError("Text or seed changed")
    src = x.current.item.src
    moving = pcm_hash(ex.render(src))
    if row["group"] == "old" and moving != old()[st.key(sp, u)]["pcm"]:
        raise ValueError("W72 changed")
    return dict(
        pcm=moving,
        r52=pcm_hash(speech(x.fields["r52"], row["seed"])),
        head=w["head"],
        tail=w["tail"],
        actual=w["pinyin"],
        tone=w["tone"],
        **row,
    )


def batch(job):
    sp, task = job
    person = None
    out = {}
    for u in CASES:
        p = file(sp, u)
        if task == "live" or (task == "run" and not p.exists()):
            if task == "live" and not p.exists():
                raise FileNotFoundError(p)
            if person is None:
                person = instructions.enroll(sp)
            r = observe(person, sp, u)
            st.write(p, encode(r))
        r = decode(p)
        out[st.key(sp, u)] = dict(file=fingerprint(p), **describe(r, sp, u))
        print(sp, u, flush=True)
        clean()
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=("record", "run", "report", "verify", "live"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    h = tag(a.task == "record")
    print(h, flush=True)
    if a.task in ("run", "report", "live"):
        if a.task != "run" and not INDEX.exists():
            raise FileNotFoundError(INDEX)
        groups = stream(batch, [(s, a.task) for s in st.SP], a.workers)
        rows = {k: v for g in groups for k, v in g.items()}
        miss = [k for k, v in rows.items() if v["actual"] != v["expected"]]
        st.preserve(INDEX, dict(version=h, cases=rows, mismatch=miss))
        print(len(rows), miss)


if __name__ == "__main__":
    main()
