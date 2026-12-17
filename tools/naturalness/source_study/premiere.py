"""W56a. The E25 performance score with the moving W51 male voice."""

from __future__ import annotations
import argparse
from . import study as st, repertoire as rep

NAME = "premiere"
COLLECTION = (
    ("76-Rain", "rain", ("moving", "安抚", "scene")),
    ("77-Remember", "first", ("moving", "惊喜", "低落", "气愤")),
    ("78-Night", "rainlong", ("scene",)),
    ("79-Stay", "stay", ("moving", "scene")),
)
INDEX = st.DOCS / (NAME + "-audio.json")


def tag(record=False):
    return st.lock(
        NAME, (*rep.MODULES, NAME), record, rep.inputs([u for _, u, _ in COLLECTION]), False
    )


def run(check):
    data = []
    for name, uid, keys in COLLECTION:
        x = rep.recital("welt", uid, keys, name, check)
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
