"""Six original prompts in balanced, masked listening pairs. No listening outcomes are recorded."""

from __future__ import annotations
import argparse
import numpy as np
from threadpoolctl import threadpool_limits
from ..cyber_r52.render import Voices
from ..cyber_r52.corpus import SETS, lines
from ..c0_dynamics.control import clean
from ..c0_dynamics.corpus import normalized, read, save
from ..c0_dynamics.listen import GAP, publish
from . import say, transfer
from .corpus import DEST

PROMPTS = (
    ("studio", "我刚才想了想，咱们明天再出发吧。"),
    ("studio", "等雨停了，我们去河边走走，好吗？"),
    ("sparkle", "你听，楼下是不是有人在唱歌？"),
    ("welt", "慢一点儿，前面那条小路有点滑。"),
    ("ssb0005", "我以为你走了，原来你一直都在。"),
    ("ssb0073", "还真让你猜对了，我今天没带伞。"),
)
DIR = DEST / "Pairs"


def order():
    rng = np.random.default_rng(120621)
    # Balance the two studio orders and the four clone orders separately.
    return [*rng.permutation([0, 1]), *rng.permutation([0, 1, 0, 1])]


def run(check):
    tag = transfer.verify()
    old = {normalized(r["text"]) for name in SETS for r in lines(name)}
    prompts = {normalized(text) for _, text in PROMPTS}
    if len(prompts) != len(PROMPTS) or old & prompts:
        raise ValueError("Overlapping evaluation text")
    if not check:
        DIR.mkdir(exist_ok=True, parents=True)
    voices = Voices()
    items = []
    for j, ((sp, text), flip) in enumerate(zip(PROMPTS, order(), strict=True)):
        uid = f"pair{j+1:02d}"
        seed = 2026 + j
        with threadpool_limits(limits=1):
            engine = say.from_text(text, sp, seed, voices=voices)
            labels = ["base", "anchor"][:: (-1 if flip else 1)]
            takes = [engine.render(k).signal for k in labels]
        result = publish(
            DIR, uid, labels, takes, uid=uid, sp=sp, text=text, kind="new_text", check=check
        )
        result["seed"] = seed
        items.append(result)
        print(uid, sp, result["sha256"][:14], flush=True)
    name = DIR / "answers.json"
    obj = dict(version=tag, gap=GAP, items=items)
    if not check and not name.exists():
        save(name, obj)
    if read(name) != obj:
        raise ValueError("Unexpected listening key")
    clean()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    run(p.parse_args().check)
