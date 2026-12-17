"""W26. Crossed text carriers and novel lines. Only the original text planner is cached."""

from __future__ import annotations
import argparse
import numpy as np
from ..c0_dynamics.control import clean, validate
from ..c0_dynamics.corpus import normalized, digest, read, save
from ..c0_dynamics.public import pcm_hash
from ..c0_dynamics.render import speech
from . import corpus, extended, lingual

PAIRS = (
    ("这世上", "不可能"),
    ("这世上", "什么呢"),
    ("还有谁", "不可能"),
    ("有可能", "不可能"),
    ("下雪天", "看日落"),
    ("水晶石", "红玛瑙"),
    ("说真话", "讲道理"),
    ("市中心", "大门口"),
)
FORMS = (
    ("", "和", "这几个字。"),
    ("从", "读到", "。"),
    ("你说", "，我说", "。"),
    ("请你先念", "，再念", "。"),
)
NEW = (
    "有些事，等我们回到车上再说吧。",
    "你真的相信，时间可以倒流吗？",
    "门外的风停了，屋子里渐渐安静下来。",
    "往前走吧。我会在这里，等你们回来。",
)
INDEX = corpus.DOCS / "scripts.json"


def from_text(text, seed, voices=None):
    from ..cyber_r52.render import MandarinCloner, Voices

    if not isinstance(text, str) or not normalized(text) or not 2026 <= seed < 2**31:
        raise ValueError("请使用普通话短句和有效的整数种子。")
    text = text.strip()
    v = Voices() if voices is None else voices
    d = v.speak("Calibrated", dict(text=text, seed=seed, uid="text", sp="welt"))
    c = d.ctrl.copy()
    c.n_samples = len(d.wav)
    validate(c)
    if pcm_hash(d.wav) != pcm_hash(speech(c, seed)):
        raise ValueError("Calibrated controls did not reproduce the base waveform")
    w, b = lingual.landmarks(text, c, v.engines[MandarinCloner]._planner)
    clean()
    return c, w, np.asarray(b, int)


def line(uid, text, s, **kw):
    return dict(uid=uid, text=text, seed=s, sp="welt", content=digest(text), **kw)


def cases():
    for i, (a, b) in enumerate(PAIRS):
        for j, (x, y, z) in enumerate(FORMS):
            for flip in (False, True):
                u, v = (b, a) if flip else (a, b)
                left = len(normalized(x))
                right = left + len(u) + len(normalized(y))
                yield line(
                    f"w26_{i}_{j}_{int(flip)}",
                    x + u + y + v + z,
                    2300 + 4 * i + j,
                    pair=i,
                    carrier=j,
                    swap=flip,
                    chunks=[[left, left + len(u)], [right, right + len(v)]],
                    phrases=[u, v],
                )


def novel():
    return [line(f"story_{i}", q, 2478 + i) for i, q in enumerate(NEW)]


def plan_path(r):
    return corpus.CACHE / "scripts" / (r["uid"] + ".json")


def load(r):
    if r not in list(cases()) + novel():
        raise ValueError("Unknown script")
    d = read(plan_path(r))
    if d["script"] != r or d["version"] != corpus.VERSION:
        raise ValueError("Plan changed")
    c = corpus.load(r, True)
    w = d["words"]
    if "".join(q["hanzi"] for q in w) != normalized(r["text"]):
        raise ValueError("Retokenized script")
    if "chunks" in r:
        if ["".join(q["hanzi"] for q in w[a:b]) for a, b in r["chunks"]] != r["phrases"]:
            raise ValueError("Carrier mismatch")
    return c, w, np.asarray(d["base"], int)


def run(check):
    existing = {normalized(r["text"]) for r in corpus.rows() + extended.rows() if r["text"]}
    entries = []
    for r in [*cases(), *novel()]:
        t = normalized(r["text"])
        if t in existing:
            raise ValueError("Duplicated script")
        existing.add(t)
        if not check:
            from ..cyber_r52.render import MandarinCloner

            corpus.extract(r)
            p = plan_path(r)
            if not p.exists():
                planner = corpus.voices().engines.get(MandarinCloner)
                w, b = lingual.landmarks(
                    r["text"], corpus.load(r, True), planner=planner._planner if planner else None
                )
                save(p, dict(script=r, version=corpus.VERSION, words=w, base=b.tolist()))
        c, w, b = load(r)
        entries.append(
            dict(
                script=r, plan=corpus.fingerprint(plan_path(r)), pcm=pcm_hash(speech(c, r["seed"]))
            )
        )
        print(r["uid"], len(w), c.n_samples, flush=True)
    if not check and not INDEX.exists():
        save(INDEX, entries)
    if read(INDEX) != entries:
        raise ValueError("Scripts changed")
    clean()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    run(p.parse_args().check)
