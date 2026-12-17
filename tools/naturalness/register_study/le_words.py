"""W41. Plan positive and negative controls for an extra weak syllable."""

from __future__ import annotations
import argparse
import numpy as np
from ..c0_dynamics.corpus import read, save, normalized, fingerprint
from ..c0_dynamics.control import clean
from . import scripts, corpus, lingual, extended

ROOT = corpus.CACHE / "le_words"
INDEX = corpus.DOCS / "le-words.json"
PREFIX = (
    "屋里的孩子终于",
    "这座小城慢慢",
    "我想办法让你先",
    "等到走廊渐渐",
    "天地又一次",
    "车厢里一下子",
    "人群突然",
    "他的心很快",
)


def cases():
    for i, a in enumerate(PREFIX):
        for v, word in enumerate(("", "了")):
            yield scripts.line(f"le_{i}_{v}", a + "安静" + word + "下来。", 6152 + i, truth=v)
    r = corpus.rows("probe", "welt")[0]
    yield scripts.line("le_actual", r["text"].replace("安静下来", "安静了下来"), r["seed"], truth=1)


def path(r):
    if r not in list(cases()):
        raise ValueError("Unknown text")
    return ROOT / (r["uid"] + ".json")


def load(r):
    d = read(path(r))
    w = d["words"]
    if (r, corpus.VERSION, normalized(r["text"])) != (
        d["r"],
        d["version"],
        "".join(q["hanzi"] for q in w),
    ):
        raise ValueError("Text mismatch")
    return corpus.load(r, True), w, np.array(d["b"], int)


def run(check):
    from ..cyber_r52.render import MandarinCloner

    out = []
    seen = {normalized(r["text"]) for r in corpus.rows() + extended.rows() if r["text"]}
    for r in cases():
        p = path(r)
        if normalized(r["text"]) in seen:
            raise ValueError("Repeated script")
        seen.add(normalized(r["text"]))
        if not check:
            corpus.extract(r)
            if not p.exists():
                engine = corpus.voices().engines.get(MandarinCloner)
                w, b = lingual.landmarks(
                    r["text"], corpus.load(r, True), engine._planner if engine else None
                )
                save(p, dict(r=r, version=corpus.VERSION, words=w, b=np.asarray(b).tolist()))
        _, w, _ = load(r)
        out.append(
            dict(
                row=r,
                sha256=fingerprint(p),
                syllables=[t["pinyin"] for t in w[-(4 + r["truth"]) :]],
            )
        )
        print(r["uid"], out[-1]["syllables"], flush=True)
    if not check and not INDEX.exists():
        save(INDEX, out)
    if out != read(INDEX):
        raise ValueError("Words changed")
    clean()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    run(p.parse_args().check)
