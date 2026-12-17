"""Two fixed pilot comparisons of the extra scalar, synthesized only from numeric controls."""

from __future__ import annotations
import argparse
from pathlib import Path
from . import pulse_study, source_code
from .control import clean, load, select
from .corpus import save, read
from .gating import Synth
from .listen import DEST, PILOT, publish, GAP

NAMES = ("11-Pulse", "12-Counting")
LINES = ("此种要求只能用荒唐来形容", "七八四三零二零一")


def main(dest, check):
    tag = pulse_study.verify()
    pilot = {r["uid"]: r for r in select(["pilot"])}
    results = []
    for name, uid, text in zip(NAMES, PILOT, LINES, strict=True):
        r = pilot[uid]
        c = load(r)
        t = source_code.read(r)
        depth = pulse_study.load_depth(r, tag)
        q = Synth(c, r["seed"])
        fs = [
            q.core.output.normalized,
            q.core.solve(t, pulse_study.CONFIG.fit).signal,
            q.solve(t, depth, pulse_study.CONFIG)[0],
        ]
        item = publish(
            dest,
            name,
            ["原 C0", "功率与两个周期矩", "再给一个高频调制度"],
            fs,
            uid=uid,
            sp=r["sp"],
            text=text,
            kind="C0",
            check=check,
        )
        results.append(item)
        print(name, item["sha256"])
    path = dest / "pulse.json"
    data = dict(version=tag, gap=GAP, items=results)
    if not check and not path.exists():
        save(path, data)
    if read(path) != data:
        raise ValueError("Mismatch in comparison metadata")
    clean()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dest", type=Path, default=DEST)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    main(args.dest, args.check)
