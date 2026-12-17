"""W79b. Blind weak-context transcription and held-out checks, same fixed seed."""

from __future__ import annotations
import argparse
from ..c0_dynamics.corpus import read, digest
from ..c0_dynamics.public import pcm_hash
from ..register_study import playlist
from ..harmonic_study import examples as ex
from . import study as st, frozen, material as ma, support

NAME = "transcribe"
INDEX = st.DOCS / (NAME + "-audio.json")
DEPS = (*frozen.DEPS, NAME)
CARD = (*(f"t_0_{i}" for i in range(4)), *(f"extra_0_{i}" for i in (0, 5, 6)))
ROUNDS = (("127-Ink", "read"), ("128-Cue", "long"))
HELD = (("129-Echo", "welt"), ("130-Echo", "huo"), ("131-Echo", "zhuang"))


def tag(record=False):
    return st.lock(NAME, DEPS, record, (frozen.INDEX, ma.INDEX, support.INDEX))


def order(key, items):
    return sorted(items, key=lambda x: digest("W79/b/" + key + "/" + x))


def render(sp, u, arm):
    z = ma.load(sp, u)
    r = ma.CASES[u]
    v = z.current
    k = r["index"]
    if v.words[k]["pinyin"] != r["expected"]:
        raise ValueError("Unexpected target")
    cost = support.cost(z) if sp == "welt" else None
    item, log = frozen.intervention(v, k, cost, arm)
    y = ex.render(item.src)
    if u in ma.HELDOUT:
        h = read(frozen.INDEX)["pcm"][st.key(sp, u)][arm]
        if pcm_hash(y) != h:
            raise ValueError("Different held-out recording")
    return y, dict(
        arm=arm,
        code=u,
        answer=r["expected"],
        letter=r["letter"],
        seed=r["seed"],
        span=item.spans[k].tolist(),
        text=r["text"],
        applied=log,
    )


def one(name, sp, arm, items, check):
    ids = order(name, items)
    detail = []
    waves = []
    for u in ids:
        y, d = render(sp, u, arm)
        waves.append(y)
        detail.append(d)
    info = playlist.publish(
        st.DEST,
        name,
        ids,
        waves,
        sp=sp,
        uid=name,
        text=" / ".join(p["text"] for p in detail),
        only_check=check,
    )
    return info, detail


def build(check):
    files = []
    key = {}
    for name, arm in ROUNDS:
        f, r = one(name, "welt", arm, CARD, check)
        files.append(f)
        key[name] = r
    for index, (name, sp) in enumerate(HELD):
        cases = [f"hold_{j}_{(j+index+1)%4}" for j in range(4)]
        f, r = one(name, sp, "read", cases, check)
        files.append(f)
        key[name] = r
    return dict(files=files, answers=key)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=("record", "run", "verify", "report"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    h = tag(a.task == "record")
    print(h, flush=True)
    if a.task in ("run", "report"):
        if a.task == "report" and not INDEX.exists():
            raise FileNotFoundError(INDEX)
        if a.task == "run":
            st.DEST.mkdir(parents=True, exist_ok=True)
        q = build(a.task == "report")
        st.preserve(INDEX, dict(version=h, **q))
        for f in q["files"]:
            print(f["file"], f["frames"], f["sha256"])


if __name__ == "__main__":
    main()
