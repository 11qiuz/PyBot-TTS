"""W62a. Identical texts for all purposes, tones, sources and actors."""

from __future__ import annotations
import argparse
import ast
import io
import json
import numpy as np
from ..c0_dynamics.control import clean, stream, validate
from ..c0_dynamics.public import pcm_hash, FIELDS
from ..c0_dynamics.corpus import read, fingerprint
from ..register_study import scripts
from ..harmonic_study import mixture, flow, examples as ex, say
from ..source_study import local, speakers, scenes, timed, score, take
from . import study as st

NAME = "lines"
INDEX = st.DOCS / "lines.json"
OLD = st.REPO / "tools/expressive_research/action_delivery_probe.py"
PRIOR = {
    "wait_loc": "你在**那边**等我。",
    "door_close": "你把那扇门**关**上。",
    "forbid_neg": "这件事**不能**告诉他。",
    "stay_neg": "你先**别**走。",
    "come_verb": "你跟我一起**过**来。",
    "listen_verb": "你**听**我说完。",
}
NEW = {
    "lamps": "你先把**灯**打开。",
    "sit": "你在这儿**坐**一会儿。",
    "path": "我们从**这边**走吧。",
    "hand": "你把**手**给我。",
    "again": "让我再**看**一眼好吗？",
    "meet": "我们**明天**再见。",
}
ACTS = ("提醒", "挽留", "命令", "试探", "呼唤", "安抚", "示警", "强撑")
FOCUS = {**PRIOR, **NEW}
SCENES = {k: timed.parse(s)[0].text for k, s in scenes.LINES.items()}
ADDED = {
    "walkjoin": "你听，雨已经停了。要不要一起出去走走？",
    "hiding": "你听，外面好像有人。",
    "calling": "等等，前面有一辆车！",
    "shoes": "鞋子都湿了，要不要进来坐一会儿？",
    "lamp": "灯还亮着。要不要去看看？",
    "ask": "你愿意陪我，再走一段路吗？",
    "window": "小心，窗户还开着！",
    "wait": "别动，等我过来！",
    "push": "当心，后面有人！",
    "rainbow": "雨停了，天晴了。",
}
TEXTS = {**{k: s.replace("*", "") for k, s in FOCUS.items()}, **SCENES, **ADDED}


def inputs(ids=TEXTS, voices=st.SP):
    return [INDEX, *(file(s, u) for s in voices for u in ids)]


def tag(record=False):
    src = ast.parse(OLD.read_text(encoding="utf-8-sig"))
    constants = {
        z.targets[0].id: ast.literal_eval(z.value)
        for z in src.body
        if isinstance(z, ast.Assign)
        and isinstance(z.targets[0], ast.Name)
        and z.targets[0].id in ("ACTS", "FIXED_LINES")
    }
    if constants["ACTS"] != ACTS or {k: t for k, t, i in constants["FIXED_LINES"]} != PRIOR:
        raise ValueError("Original action probe changed")
    return st.lock(NAME, (NAME,), record, (OLD, scenes.INDEX))


def file(sp, uid):
    if uid not in TEXTS:
        raise ValueError("Unknown line")
    return st.CACHE / NAME / (st.key(sp, uid) + ".npz")


def enroll(sp):
    if sp == "welt":
        return None
    if read(local.SOURCE) != local.metadata(local.ROOT):
        raise ValueError("Local references changed")
    cl = speakers.enrollment()
    return cl, cl.enroll("local", [local.source(sp)])


def compile_text(sp, text, voice):
    if sp == "welt":
        return scripts.from_text(text, st.SEED, say.planner())
    (c, seed, w, t), _ = speakers.native(*voice, text, st.SEED)
    return c, w, t


def store(sp, uid, info):
    c, w, t = info
    f = io.BytesIO()
    np.savez_compressed(
        f,
        n=c.n_samples,
        sp=sp,
        seed=st.SEED,
        words=json.dumps(w, sort_keys=True),
        text=TEXTS[uid],
        times=t,
        **{k: getattr(c, k) for k in FIELDS},
    )
    st.write(file(sp, uid), f.getvalue())


def load(sp, uid, verify=True):
    from exp_20_pybot_larynx.larynx.synth import LarynxControl

    path = file(sp, uid)
    if verify and read(INDEX)["cases"][sp][uid]["file"] != fingerprint(path):
        raise ValueError("Changed input " + str(path))
    with np.load(path, allow_pickle=False) as u:
        if (
            str(u["sp"]) != sp
            or int(u["seed"]) != st.SEED
            or str(u["text"]) != TEXTS[uid]
            or set(u.files) != set(FIELDS) | {"sp", "n", "text", "words", "seed", "times"}
        ):
            raise ValueError("Changed text or voice")
        c = validate(LarynxControl(n_samples=int(u["n"]), **{k: u[k] for k in FIELDS}))
        w = json.loads(str(u["words"]))
        t = u["times"]
    if score.annotated(w) != TEXTS[uid]:
        raise ValueError("Wrong transcription")
    return c, st.SEED, w, t


def setup(sp, uid, verify=True):
    info = load(sp, uid, verify)
    return mixture.setup(*info) if sp == "welt" else speakers.setup(info)


def voice(job):
    sp, check, rebuild = job
    result = {}
    identity = dict(
        name="welt" if sp == "welt" else "local",
        sources=[] if sp == "welt" else [read(local.SOURCE)[sp]["sha256"]],
    )
    who = None
    for uid, text in TEXTS.items():
        path = file(sp, uid)
        if not check and (not path.exists() or rebuild):
            if who is None:
                who = enroll(sp)
            store(sp, uid, compile_text(sp, text, who))
        a = setup(sp, uid, False)
        baseline = pcm_hash(ex.render(flow.voice(a, "moving")))
        d = dict(text=text, file=fingerprint(path), moving=baseline, words=len(a.words))
        if uid in SCENES and (sp == "welt" or uid != "sound"):
            line = scenes.LINES[uid]
            script, req = timed.parse(line)
            q = take.perform_line(
                a, script, req, text=line, identity=identity, strict=True, accent="protected"
            )
            target = read(st.ss.DEST / "renders" / (sp + "-" + uid + ".json"))
            if q.receipt != target:
                raise ValueError("Old text controls not reproduced")
            d["w61"] = target["sha256"]
        result[uid] = d
        print(sp, uid, baseline[:8], flush=True)
        clean()
    return sp, result


def run(token, workers, check, rebuild):
    jobs = [(s, check, rebuild) for s in st.SP]
    rows = dict(stream(voice, jobs, workers))
    if check and not INDEX.is_file():
        raise FileNotFoundError(INDEX)
    st.preserve(INDEX, dict(version=token, seed=st.SEED, cases=rows))
    print("texts", sum(map(len, rows.values())), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=("record", "verify", "run", "rebuild", "report"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    t = tag(a.task == "record")
    print(t, flush=True)
    if a.task in ("run", "rebuild", "report"):
        run(t, a.workers, a.task == "report", a.task == "rebuild")
