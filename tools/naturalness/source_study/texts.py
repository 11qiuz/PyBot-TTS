"""Transcript-only cases for carrying the rain reading into a conversation."""

from __future__ import annotations
import argparse
import io
import json
import numpy as np
from ..c0_dynamics.control import clean, validate
from ..c0_dynamics.public import pcm_hash, FIELDS
from ..c0_dynamics.corpus import read, fingerprint
from ..register_study import scripts, corpus
from ..harmonic_study import examples as ex, mixture as m, flow, say
from . import study as st

NAME = "texts"
RAIN = "你听，雨已经停了。再过一会儿，我们就能看见星星了。"
PIN = "45b2a2884ab7be84ef79310b3f34129898132a4e4aa35eb99f760a95446374f1"
SEED = 6391
# Exact transcript, fresh controlled variations and a small new dialogue.
LINES = {
    "rain": RAIN,
    "second": RAIN,
    "third": RAIN,
    "one": "你听雨已经停了。再过一会儿我们就能看见星星了。",
    "run": "你听雨已经停了再过一会儿我们就能看见星星了。",
    "compress": "你听，雨已经停了，再过一会儿，我们就能看见星星了。",
    "moon": "你看，云已经散了。再往前走，我们就能看见月亮了。",
    "light": "别怕，灯已经亮了。再等一会儿，大家就都回来了。",
    "home": "你听，是列车的声音。走吧，我们回家。",
    "door": "别开门。你听，外面好像还有人。",
    "still": "你还记得吗？那天夜里，我们也是这样等着天亮的。",
    "stay": "等一下。你真的，已经决定要走了吗？",
    "decide": "这一次，我想听听你自己的选择。",
    "answer": "我知道。你已经做得很好了。",
    "promise": "我答应过你，一定会带你回去。",
    "lightning": "等等，先别动！听我说，慢慢往后退。",
    "first": "原来，你一直都记得。",
    "arrival": "我们到了。欢迎回家。",
    "name": "这一次，是我替你保管它。",
    "miss": "我还以为，再也见不到你了。",
    "rainlong": "别担心。你听，雨已经停了。再过一会儿，我们就能看见星星了。到那时候，我再慢慢讲给你听。",
    "sky": "将有无数的人越过他的身躯，飞上更高的天际。",
    "normal": "明天上午，列车将抵达下一站。请各位提前做好准备。",
    "late": "都这么晚了，你怎么还没睡？",
}
SEEDS = {"second": 16293, "third": 34821}
INDEX = st.DOCS / (NAME + ".json")


def tag(record=False):
    files = sorted(st.hs.DOCS.glob("*.npz")) + sorted(corpus.DOCS.glob("*.npz"))
    return st.lock(NAME, ("texts",), record, tuple(files), False)


def line(uid):
    return scripts.line(uid, LINES[uid], SEEDS.get(uid, SEED))


def path(uid):
    if uid not in LINES:
        raise ValueError("Unknown line")
    return st.CACHE / NAME / (uid + ".npz")


def enroll(uid):
    r = line(uid)
    c, w, t = scripts.from_text(r["text"], r["seed"], say.planner())
    data = io.BytesIO()
    np.savez_compressed(
        data,
        n=c.n_samples,
        script=json.dumps(r, sort_keys=True),
        words=json.dumps(w, sort_keys=True),
        times=t,
        version=corpus.VERSION,
        **{k: getattr(c, k) for k in FIELDS},
    )
    st.write(path(uid), data.getvalue())


def load(uid, verify=True):
    from exp_20_pybot_larynx.larynx.synth import LarynxControl

    r = line(uid)
    if verify and read(INDEX)["cases"][uid]["file"] != fingerprint(path(uid)):
        raise ValueError("Changed transcript controls")
    with np.load(path(uid), allow_pickle=False) as p:
        if (
            json.loads(str(p["script"])) != r
            or str(p["version"]) != corpus.VERSION
            or set(p.files) != set(FIELDS) | {"script", "times", "words", "version", "n"}
        ):
            raise ValueError("Mismatched control")
        c = validate(LarynxControl(n_samples=int(p["n"]), **{k: p[k] for k in FIELDS}))
        w, t = json.loads(str(p["words"])), p["times"]
    return c, r["seed"], w, t


def state(uid):
    return m.setup(*load(uid))


def run(token, check, rebuild):
    data = {}
    for uid in LINES:
        if not check and (not path(uid).exists() or rebuild):
            enroll(uid)
        info = load(uid, False)
        a = m.setup(*info)
        moving = flow.voice(a, "moving")
        h = pcm_hash(ex.render(moving))
        if uid == "rain" and h != PIN:
            raise ValueError("Cannot reproduce rain")
        data[uid] = dict(
            **line(uid),
            file=fingerprint(path(uid)),
            samples=moving.control.n_samples,
            plan=pcm_hash(ex.render(a.plan)),
            moving=h,
        )
        print(uid, h[:12], flush=True)
        clean()
    if check and not INDEX.exists():
        raise FileNotFoundError("No published text register")
    st.preserve(INDEX, dict(version=token, cases=data))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=("record", "verify", "run", "report", "rebuild"))
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    t = tag(args.task == "record")
    print(t, flush=True)
    if args.task in ("run", "report", "rebuild"):
        run(t, args.task == "report", args.task == "rebuild")
