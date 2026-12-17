"""Real text minimal pairs. Only input text changes, and the planner is free to respond."""

from __future__ import annotations
import argparse
import numpy as np
from ..c0_dynamics.corpus import normalized, read, save, fingerprint
from ..c0_dynamics.control import clean
from ..c0_dynamics.public import pcm_hash
from ..c0_dynamics.render import speech
from . import corpus, lingual, scripts, extended

INDEX = corpus.DOCS / "dental-words.json"
ROOT = corpus.CACHE / "dentals"
FORMS = (
    "请念一遍#这个字。",
    "你说的#是什么意思？",
    "听清楚了，是#。",
    "从头开始念，#，请继续。",
    "先写一个#字，再接着往下写。",
    "我说的是#，你再看一看。",
    "接下来请读#字。",
    "我刚才听见了#这个字。",
)
WORDS = (("天", "颠"), ("他", "搭"), ("通", "东"), ("题", "笛"), ("套", "到"))


def cases():
    for i, (t, d) in enumerate(WORDS):
        for j, form in enumerate(FORMS):
            for is_t, syllable in enumerate((d, t)):
                prefix, tail = form.split("#")
                yield scripts.line(
                    f"td_{i}_{j}_{is_t}",
                    prefix + syllable + tail,
                    4771 + 10 * i + j,
                    index=len(normalized(prefix)),
                    pair=i,
                    frame=j,
                    letter=syllable,
                    onset=("t" if is_t else "d"),
                )


def path(r):
    if r not in list(cases()):
        raise ValueError("Unknown test sentence")
    return ROOT / (r["uid"] + ".json")


def load(r):
    d = read(path(r))
    if (r, corpus.VERSION) != (d["row"], d["version"]):
        raise ValueError("Changed carrier")
    ix = r["index"]
    w = d["words"]
    if w[ix]["hanzi"] != r["letter"] or w[ix]["onset"] != r["onset"]:
        raise ValueError((r, w[ix]))
    return corpus.load(r, True), w, np.asarray(d["spans"], int)


def run(report):
    rows = []
    seen = {normalized(r["text"]) for r in corpus.rows() + extended.rows() if r["text"]}
    for r in cases():
        content = normalized(r["text"])
        if content in seen:
            raise ValueError("Repeated carrier")
        seen.add(content)
        p = path(r)
        if not report:
            from ..cyber_r52.render import MandarinCloner

            corpus.extract(r)
            if not p.exists():
                engine = corpus.voices().engines.get(MandarinCloner)
                c = corpus.load(r, True)
                w, t = lingual.landmarks(r["text"], c, engine._planner if engine else None)
                save(p, dict(row=r, version=corpus.VERSION, words=w, spans=t.tolist()))
        c, w, t = load(r)
        q = w[r["index"]]
        record = dict(
            row=r,
            pron=q["pinyin"],
            rime=q["rime"],
            tone=q["tone"],
            plan=fingerprint(p),
            pcm=pcm_hash(speech(c, r["seed"])),
        )
        if r["onset"] == "t":
            other = rows[-1]
            if other["rime"] != q["rime"] or other["tone"] != q["tone"]:
                raise ValueError((other, record))
        rows.append(record)
        print(r["uid"], q["pinyin"], flush=True)
    if not report and not INDEX.exists():
        save(INDEX, rows)
    if read(INDEX) != rows:
        raise ValueError("Carrier control")
    clean()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    run(p.parse_args().check)
