"""Predeclare the text for lexical, delivery and consonant studies.

Each entry stores only the real-valued controls computed from text. Keep
the original underlying tone when the planner reports a different surface
tone. Never replace a text control with a recording.
"""

from __future__ import annotations
import argparse
import io
import json
import numpy as np
from ..c0_dynamics.public import FIELDS, pcm_hash
from ..c0_dynamics.control import clean, stream, validate
from ..c0_dynamics.corpus import read, fingerprint
from ..register_study import scripts
from ..harmonic_study import say, mixture, flow, examples as ex
from ..source_study import local, speakers, score
from . import study as st, lines

NAME = "corpus"
INDEX = st.DOCS / (NAME + ".json")
LEXICAL = {
    "palm": "你把手伸出来。",
    "hold": "请把手给我。",
    "cup": "你把水给我。",
    "umbrella": "你把伞给我。",
    "owner": "把手里的东西收好。",
    "write": "把手放在这里。",
    "tomorrow": "我想给你买把伞。",
    "fruit": "我想买点水果。",
    "rice": "请给我两碗米饭。",
    "side": "我在这边等你。",
    "direction": "我们往那边走吧。",
    "twice": "这一遍你听清了吗？",
    "repeat": "请你再说一遍。",
    "near": "你先坐在我旁边。",
    "pair_hand": "我说的是手。",
    "pair_take": "我说的是收。",
    "pair_side": "我说的是边。",
    "pair_round": "我说的是遍。",
}
SCENES = {
    "home": "我没事。真的，我只是有点想家了。",
    "returning": "你回来了。我还以为，再也见不到你了。",
    "alone": "你先走，我很快就来。",
    "forgive": "没关系，我没有怪你。",
    "again": "我说了，别再跟着我！",
    "touch": "别碰它。我说了，别碰它！",
    "night": "我等了你整整一夜。你知道吗？",
    "shout": "快回来！桥要塌了！",
    "back": "别过来！往后退，快！",
    "lost": "我在这里，你听得到吗？",
    "rain": "雨停了。你还会回来吗？",
    "relief": "医生说，我可以回家了。",
    "letter": "这封信，你还留着啊。",
    "birthday": "生日快乐！许个愿吧。",
    "keep": "你先别走。我还有话想跟你说。",
    "nightfall": "天快黑了。我们一起回去吧。",
}
SKY = {
    "rise": "一直飞到天际。",
    "flight": "越过山顶，飞上更高的天际。",
    "clear": "雨停了，天晴了。",
    "far": "你看，天边亮了。",
    "tomorrow_sky": "我们明天见。",
    "sweet": "这颗糖很甜。",
    "stick": "请把它贴在墙上。",
    "bumpy": "这辆车有点颠。",
    "sky_a": "我说的是天。",
    "sky_b": "我说的是颠。",
    "sky_c": "我说的是贴。",
    "sky_d": "我说的是添。",
}
TEXTS = {**LEXICAL, **SCENES, **SKY}
# The two troublesome baseline strings are checked against the W62a byte digests.
PRIOR = {"old_hand": "hand", "old_path": "path"}
TEXTS.update({new: lines.TEXTS[old] for new, old in PRIOR.items()})


def file(sp, uid):
    if uid not in TEXTS:
        raise ValueError("Unknown case")
    return st.CACHE / NAME / (st.key(sp, uid) + ".npz")


def inputs(ids=TEXTS, voices=st.SP):
    return [INDEX, *(file(sp, u) for sp in voices for u in ids)]


def tag(record=False):
    lines.tag()
    return st.lock(NAME, ("lines", NAME), record, (lines.INDEX, local.SOURCE))


def make(sp, uid, reader):
    text = TEXTS[uid]
    if sp == "welt":
        from ..cyber_r52.render import MandarinCloner

        c, w, t = scripts.from_text(text, st.SEED, reader)
        planner = reader.engines[MandarinCloner]._planner
    else:
        (c, _, w, t), _ = speakers.native(*reader, text, st.SEED)
        planner = reader[0]._planner
    pronunciation = planner.plan(text)
    for z, word in zip(pronunciation.units, w, strict=True):
        if (str(z["pinyin"]), str(z["hanzi"]), int(z["tone"])) != (
            word["pinyin"],
            word["hanzi"],
            word["tone"],
        ):
            raise ValueError("Lexical plan not repeatable")
        word["lexical_tone"] = int(z["lexical_tone"])
    f = io.BytesIO()
    np.savez_compressed(
        f,
        n=c.n_samples,
        sp=sp,
        seed=st.SEED,
        text=text,
        words=json.dumps(w, sort_keys=True),
        times=t,
        **{k: getattr(c, k) for k in FIELDS},
    )
    st.write(file(sp, uid), f.getvalue())


def setup(sp, uid, verify=True):
    from exp_20_pybot_larynx.larynx.synth import LarynxControl

    path = file(sp, uid)
    if verify and read(INDEX)["cases"][sp][uid]["file"] != fingerprint(path):
        raise ValueError("Changed speech plan")
    with np.load(path, allow_pickle=False) as z:
        if (str(z["sp"]), int(z["seed"]), str(z["text"])) != (sp, st.SEED, TEXTS[uid]) or set(
            z.files
        ) != set(FIELDS) | {"n", "sp", "text", "words", "times", "seed"}:
            raise ValueError("Unexpected input")
        c = validate(LarynxControl(n_samples=int(z["n"]), **{k: z[k] for k in FIELDS}))
        w = json.loads(str(z["words"]))
        t = z["times"]
    if score.annotated(w) != TEXTS[uid]:
        raise ValueError("Text mismatch")
    info = c, st.SEED, w, t
    return mixture.setup(*info) if sp == "welt" else speakers.setup(info)


def voice(job):
    sp, check, rebuild = job
    result = {}
    reader = None
    for key in (*PRIOR, *LEXICAL, *SCENES, *SKY):
        p = file(sp, key)
        if not check and (rebuild or not p.is_file()):
            if reader is None:
                reader = say.planner() if sp == "welt" else lines.enroll(sp)
            make(sp, key, reader)
        a = setup(sp, key, False)
        h = pcm_hash(ex.render(flow.voice(a, "moving")))
        if key in PRIOR and h != read(lines.INDEX)["cases"][sp][PRIOR[key]]["moving"]:
            raise ValueError("W62a not reproduced")
        result[key] = dict(
            file=fingerprint(p),
            text=TEXTS[key],
            moving=h,
            lexical=[q["lexical_tone"] for q in a.words],
            surface=[q["pinyin"] for q in a.words],
        )
        print(sp, key, h[:10], flush=True)
        clean()
    return sp, result


def run(token, workers, check, rebuild):
    cases = dict(stream(voice, [(s, check, rebuild) for s in st.SP], workers))
    if check and not INDEX.exists():
        raise FileNotFoundError(INDEX)
    st.preserve(INDEX, dict(version=token, cases=cases))
    print(len(TEXTS) * len(st.SP), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=("record", "verify", "run", "report", "rebuild"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    t = tag(a.task == "record")
    print(t, flush=True)
    if a.task in ("run", "report", "rebuild"):
        run(t, a.workers, a.task == "report", a.task == "rebuild")
