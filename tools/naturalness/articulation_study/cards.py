"""W72a. Text-only material fixed before the new contrasts are measured."""

from __future__ import annotations
import argparse
import io
import json
from dataclasses import dataclass
import numpy as np
from ..c0_dynamics.control import clean, stream, validate
from ..c0_dynamics.public import FIELDS, pcm_hash
from ..c0_dynamics import excitation
from ..c0_dynamics.corpus import read, fingerprint, normalized
from ..harmonic_study import examples as ex, performance
from ..phrase_study import corpus as corp
from ..source_study import local
from . import study as st, threadclock

NAME = "cards"
INDEX = st.DOCS / (NAME + ".json")
DEPS = ("threadclock", "clocks", "panel", "bend", NAME)
CARRIERS = (
    "下一个字是{}。",
    "我念{}，你来写。",
    "请把{}写在这里。",
    "刚才读的是{}吗？",
    "先读{}再读风。",
    "听好了，我说{}。",
    "最后一个是{}字。",
    "你听清楚了，是{}。",
)
TD = (("天", "tian1"), ("贴", "tie1"), ("颠", "dian1"), ("爹", "die1"))
OTHER = (
    ("先", "xian1"),
    ("些", "xie1"),
    ("牵", "qian1"),
    ("切", "qie1"),
    ("煎", "jian1"),
    ("接", "jie1"),
)
NEW = {
    "sun": "雨真的停了。你看，天边亮起来了。",
    "nighttrain": "别担心，明天一早我来接你。",
    "birds": "她抬起头，看见一群鸟飞向天际。",
    "letter": "等一下，你把邮票贴反了。",
    "road": "这段路有点颠，坐稳了。",
    "quiet": "轻一点，别吵醒她。",
    "post": "他把那封信，贴在了门边。",
    "cloud": "昨天还是阴天，今天怎么这么热？",
    "newhand": "把手给我，我们从这边过去。",
    "after": "你听，雨已经停了。再过一会儿，我们就能看见星星了。",
    "ride": "车停了。慢一点，别着急。",
    "word": "天，贴，颠，爹。",
}


def cases():
    for j, pat in enumerate(CARRIERS):
        for family, items in (("t", TD), ("x", OTHER if j in (1, 2, 5, 6) else ())):
            for i, (ch, syll) in enumerate(items):
                text = pat.format(ch)
                k = len(normalized(pat.split("{}")[0]))
                yield (
                    f"{family}_{j}_{i}",
                    dict(
                        family=family,
                        text=text,
                        carrier=j,
                        letter=ch,
                        index=k,
                        expected=syll,
                        seed=7221 + j,
                    ),
                )
    for u, text in NEW.items():
        yield u, dict(family="scene", text=text, seed=6391)


CASES = dict(cases())


@dataclass(frozen=True)
class Take:
    words: list
    item: object
    motion: tuple
    hz: float


def file(sp, u):
    if sp not in st.SP or u not in CASES:
        raise ValueError("Unknown reading")
    return st.CACHE / NAME / (st.key(sp, u) + ".npz")


def tag(record=False):
    if (
        len(CASES) != 68
        or len(set(t["text"] for t in CASES.values())) != 68
        or set(t["text"] for t in CASES.values()) & set(corp.TEXTS.values())
    ):
        raise ValueError("Duplicate text")
    return st.lock(NAME, DEPS, record, (local.SOURCE, corp.INDEX))


def encode(t, u):
    src = t.current.src
    c = src.control
    f = io.BytesIO()
    np.savez_compressed(
        f,
        n=c.n_samples,
        seed=src.seed,
        hz=t.center,
        highpass=src.highpass,
        text=CASES[u]["text"],
        words=json.dumps(t.plan.words, sort_keys=True),
        spans=t.spans,
        free=t.motion[0],
        follow=t.motion[1],
        h=src.magnitude_h,
        air=src.magnitude_n,
        **{k: getattr(c, k) for k in FIELDS},
    )
    return f.getvalue()


def load(sp, u, verify=True):
    from exp_20_pybot_larynx.larynx.synth import LarynxControl

    p = file(sp, u)
    if verify and fingerprint(p) != read(INDEX)["cases"][st.key(sp, u)]["file"]:
        raise ValueError("Input changed")
    with np.load(p, allow_pickle=False) as f:
        if (int(f["seed"]), str(f["text"])) != (CASES[u]["seed"], CASES[u]["text"]):
            raise ValueError("Unregistered text")
        c = validate(LarynxControl(n_samples=int(f["n"]), **{k: f[k] for k in FIELDS}))
        a = excitation.Sources(
            c,
            f["h"],
            f["air"],
            excitation.prepare(c, int(f["seed"])).cfg,
            float(f["highpass"]),
            int(f["seed"]),
        )
        return Take(
            json.loads(str(f["words"])),
            performance.time(a, f["spans"]),
            (f["free"], f["follow"]),
            float(f["hz"]),
        )


def enroll(sp):
    if sp != "welt" and read(local.SOURCE) != local.metadata(local.ROOT):
        raise ValueError("Reference drift")
    return threadclock.actor(() if sp == "welt" else (local.source(sp),))


def batch(job):
    sp, action = job
    voice = None
    out = {}
    for u, q in CASES.items():
        p = file(sp, u)
        check = None
        if action == "live" or (action == "run" and not p.exists()):
            if voice is None:
                voice = enroll(sp)
            t = threadclock.read(voice, q["text"], q["seed"])
            check = pcm_hash(ex.render(t.current.src))
            if action == "live" and not p.exists():
                raise FileNotFoundError(p)
            st.write(p, encode(t, u))
        s = load(sp, u, False)
        h = pcm_hash(ex.render(s.item.src))
        if check is not None and check != h:
            raise ValueError("Round trip failed")
        note = dict(q)
        if "index" in note:
            w = s.words[note["index"]]
            if w["hanzi"] != note["letter"]:
                raise ValueError("Target position")
            note.update(
                actual=w["pinyin"],
                onset=w["onset"],
                rime=w["rime"],
                head=w["head"],
                tail=w["tail"],
            )
        out[st.key(sp, u)] = dict(file=fingerprint(p), pcm=h, **note)
        print(sp, u, note.get("actual", "scene"), flush=True)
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
        jobs = [(s, a.task) for s in st.SP]
        z = {k: v for d in stream(batch, jobs, a.workers) for k, v in d.items()}
        rejected = [k for k, v in z.items() if v.get("actual") != v.get("expected")]
        st.preserve(INDEX, dict(version=h, cases=z, mismatch=rejected))
        print(len(z), rejected)


if __name__ == "__main__":
    main()
