"""Content-independent grouping, before any new offline verification."""

import argparse
from unittest.mock import patch
from ..similarity_study import study as st, blind
from . import base as b
from .base import check

DIR = b.OUT / "Blind"
KEY = b.DOC / "answer-key.json"
ARMS = ("000", "111", "edge", "inside", "smooth")
NOTE = """# 两组可选听辨 · Welt

[152](152-Welt.wav) 和 [153](153-Welt.wav) 各五遍。听任一组即可。每组是同一句，组内时钟相同，版本顺序独立打乱。每遍之间约 0.82 秒。只含从文字合成的声音。

先留意哪一遍有断续、电流声或字音突然变形，能记下大致位置更好。再分别记哪一遍最像 Welt、哪一遍最自然。听不出差异、都不自然或有并列都可以。无需猜版本。两组各自独立，没有作答期限。
"""


def version(record=False):
    return b.seal(
        "listening",
        [
            b.HERE / "listening.py",
            b.DOC / "timing-lock.json",
            b.DOC / "timing-protocol.md",
            st.HERE / "blind.py",
            st.DOCS / "bands.json",
        ],
        record,
    )


def group(task):
    h = version(task == "record")
    if task == "record":
        print(h)
        return
    data = st.read(b.MANIFEST)
    check(data["version"] == st.read(b.DOC / "timing-lock.json")["version"], "Unknown grid")
    original = next(
        r for r in st.read(st.DOCS / "bands.json")["rows"] if r["corpus"] == "fresh12"
    )
    items = []
    if task == "verify":
        check(
            KEY.is_file()
            and (DIR / "试听说明.md").is_file()
            and all((DIR / f"{i}-Welt.wav").is_file() for i in (152, 153)),
            "Missing audition",
        )
    with patch.object(blind, "DIR", DIR):
        for t in (0, 1):
            g = {
                r["shape"]: r
                for r in data["rows"]
                if r["carrier"] == t and r["uid"] == original["uid"] and r["shape"] in ARMS
            }
            check(
                set(g) == set(ARMS)
                and all(r["text"] == original["text"] for r in g.values())
                and len({r["frames"] for r in g.values()}) == 1,
                "Plan mismatch",
            )
            items.append(blind.make(152 + t, "welt", g))
    st.save(KEY, dict(version=h, source=st.sha(b.MANIFEST), items=items))
    st.store(DIR / "试听说明.md", NOTE.encode())
    print(
        "Blind groups",
        len(items),
        sum(len(t["takes"]) for t in items),
        round(sum(t["frames"] for t in items) / blind.SAMPLE, 3),
    )


if __name__ == "__main__":
    q = argparse.ArgumentParser()
    q.add_argument("task", choices=("record", "publish", "verify"))
    group(q.parse_args().task)
