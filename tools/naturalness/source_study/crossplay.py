"""W56b. Alert the listener to the unmodified within-speaker baselines in take 1."""

from __future__ import annotations
import argparse
from . import study as st, repertoire as rep, local, premiere

NAME = "crossplay"
COLLECTION = (
    ("80-Huo-Rain", "huo", 0),
    ("81-Zhuang-Rain", "zhuang", 0),
    ("82-Huo-Remember", "huo", 1),
    ("83-Zhuang-Remember", "zhuang", 1),
)
INDEX = st.DOCS / (NAME + "-audio.json")


def tag(record=False):
    local.tag()
    premiere.tag()
    return st.lock(
        NAME,
        (*rep.MODULES, "premiere", NAME),
        record,
        (*rep.inputs(("rain", "first"), tuple(local.LABELS)), premiere.INDEX),
        False,
    )


def run(check):
    data = []
    for name, sp, idx in COLLECTION:
        _, uid, keys = premiere.COLLECTION[idx]
        x = rep.recital(sp, uid, keys, name, check)
        data.append(x)
        print(name, x["sha256"], flush=True)
    if check and not INDEX.exists():
        raise FileNotFoundError("Missing output list")
    st.preserve(INDEX, data)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=("record", "verify", "run", "report"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    print(tag(a.task == "record"), flush=True)
    if a.task in ("run", "report"):
        run(a.task == "report")
