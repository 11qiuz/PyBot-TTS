"""Listening files produced only from text plans. Never render a reference signal."""

from __future__ import annotations
from functools import lru_cache
import argparse
from ..c0_dynamics.control import clean
from ..c0_dynamics.corpus import read
from ..register_study import corpus, extended, playlist, pulse_form as pf, scripts
from . import study as st, mixture as m, recover


INDEX = st.DOCS / "recover-audio.json"
NEW = (
    "别着急，等列车停稳了，我们再出发。",
    "天快亮了。你看，远处的灯已经熄了。",
    "那些没来得及说出口的话，你还记得吗？",
    "如果你愿意，我可以再讲一遍这个故事。",
)
BASIC = ("plan", "clear", "both")
SELECTION = (
    ("52-Motion", "welt_probe_02", BASIC),
    ("53-Departure", "fresh_00", BASIC),
    ("54-Return", "story_0", ("clear", "wrong", "both")),
)


@lru_cache(maxsize=1)
def planner():
    from ..cyber_r52.render import Voices

    return Voices()


def material(uid):
    if uid.startswith("fresh_"):
        i = int(uid.split("_")[1])
        if uid != f"fresh_{i:02d}" or not 0 <= i < len(NEW):
            raise ValueError("Unknown text")
        r = scripts.line(uid, NEW[i], 6389 + i)
        c, w, b = scripts.from_text(r["text"], r["seed"], planner())
    elif uid.startswith("story_"):
        r = next(row for row in scripts.novel() if row["uid"] == uid)
        c, w, b = scripts.load(r)
    else:
        r = next(row for row in st.panel() if row["uid"] == uid)
        c = corpus.load(r, True)
        w, b = extended.plan(r)
    clean()
    return r, (c, r["seed"], w, b)


def origin(uid):
    if uid.startswith("fresh_"):
        return None
    if uid.startswith("story_"):
        record = next(row for row in read(corpus.DOCS / "new-audio.json") if row["uid"] == uid)
        return next(z["input_sha256"] for z in record["takes"] if z["label"] == "plan")
    return read(st.DOCS / "factorial.json")["pcm"][uid]["1111"][0]


def render(src):
    return pf.render(pf.build(src, "bands"))


def publish(name, r, labels, waves, check, known=None):
    uid = r["uid"]
    if not check:
        st.DEST.mkdir(parents=True, exist_ok=True)
    out = playlist.publish(
        st.DEST, name, labels, waves, sp="welt", uid=uid, text=r["text"], only_check=check
    )
    out["seed"] = r["seed"]
    for item in out["takes"]:
        k = item["label"]
        if known and k in known and item["input_sha256"] != known[k][0]:
            raise ValueError("Different version for " + k)
        if k == "plan" and origin(uid) not in (None, item["input_sha256"]):
            raise ValueError("Historical baseline mismatch")
    print(name, r["text"], out["sha256"], flush=True)
    clean()
    return out


def run(check=False):
    report = read(st.DOCS / "recover.json")
    if report["version"] != recover.tag():
        raise ValueError("Changed experiment")
    rows = []
    for name, uid, labels in SELECTION:
        r, info = material(uid)
        a = m.setup(*info)
        versions = {k: render(s) for k, s in recover.generation(a) if k in labels}
        waves = [versions[k] for k in labels]
        rows.append(publish(name, r, labels, waves, check, report["pcm"].get(uid)))
    if check and not INDEX.exists():
        raise ValueError("No original manifest")
    st.preserve(INDEX, rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    run(p.parse_args().check)
