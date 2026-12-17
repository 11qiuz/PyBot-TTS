"""Reproduce a user-supplied eight-file listening set before transfer experiments."""

from __future__ import annotations
import argparse
import io
import json
from pathlib import Path
import numpy as np
from ..c0_dynamics.control import clean, validate
from ..c0_dynamics.public import pcm_hash, FIELDS
from ..c0_dynamics.corpus import read, fingerprint, WORKSPACE
from ..register_study import corpus
from ..harmonic_study import examples as ex, flow
from . import study as st, speakers, texts

NAME = "local"
ROOT = Path.home() / "Music/clonewav"
OLD = WORKSPACE / "Downloads/双声线试听-1217"
LABELS = {"huo": "藿藿", "zhuang": "庄方怡"}
PROMPTS = (
    "label",
    "rain",
    "moon",
    "light",
    "home",
    "door",
    "stay",
    "answer",
    "promise",
    "lightning",
    "first",
    "arrival",
    "miss",
    "normal",
    "late",
)
SOURCE = st.DOCS / "local-sources.json"
INDEX = st.DOCS / "local.json"


def source(sp, root=ROOT):
    return root / (LABELS[sp] + "1.wav")


def old(sp, uid, arm):
    second = {"label": "标注句", "rain": "新句"}[uid]
    third = {"plan": "R52", "moving": "动态"}[arm]
    return OLD / (LABELS[sp] + "-" + second + "-" + third + ".wav")


def metadata(root):
    data = {}
    for sp in LABELS:
        p = source(sp, root)
        text = p.with_suffix(".txt").read_text(encoding="utf-8-sig").strip()
        data[sp] = dict(sha256=fingerprint(p), transcript=text, tag=LABELS[sp], seed=texts.SEED)
    return data


def tag(record=False, root=ROOT):
    if record:
        st.preserve(SOURCE, metadata(root))
    previous = tuple(
        old(s, u, a) for s in LABELS for u in ("rain", "label") for a in ("plan", "moving")
    )
    return st.lock(
        NAME,
        ("local", "speakers", "texts"),
        record,
        (SOURCE, texts.INDEX, flow.WEIGHTS, *previous),
        False,
    )


def text(sp, uid):
    return read(SOURCE)[sp]["transcript"] if uid == "label" else texts.LINES[uid]


def file(sp, uid):
    if sp not in LABELS or uid not in PROMPTS:
        raise ValueError("Unregistered transcript")
    return st.CACHE / NAME / (sp + "_" + uid + ".npz")


def build(cl, voice, sp, uid):
    info, y = speakers.native(cl, voice, text(sp, uid), texts.SEED)
    c, s, w, t = info
    data = io.BytesIO()
    np.savez_compressed(
        data,
        n=c.n_samples,
        sp=sp,
        words=json.dumps(w, sort_keys=True),
        times=t,
        version=corpus.VERSION,
        text=text(sp, uid),
        seed=s,
        plan=pcm_hash(y),
        **{k: getattr(c, k) for k in FIELDS},
    )
    st.write(file(sp, uid), data.getvalue())


def load(sp, uid, verify=True):
    from exp_20_pybot_larynx.larynx.synth import LarynxControl

    f = file(sp, uid)
    if verify and read(INDEX)["cases"][sp][uid]["file"] != fingerprint(f):
        raise ValueError("Local text controls changed")
    with np.load(f, allow_pickle=False) as p:
        if (
            set(p.files)
            != set(FIELDS) | {"n", "sp", "words", "version", "text", "seed", "times", "plan"}
            or str(p["version"]) != corpus.VERSION
            or str(p["sp"]) != sp
            or str(p["text"]) != text(sp, uid)
            or int(p["seed"]) != texts.SEED
        ):
            raise ValueError("Incorrect speaker, text or model")
        c = validate(LarynxControl(n_samples=int(p["n"]), **{k: p[k] for k in FIELDS}))
        w, t = json.loads(str(p["words"])), p["times"]
    return c, texts.SEED, w, t


def state(sp, uid):
    return speakers.setup(load(sp, uid))


def cases(token, root, *, check=False, rebuild=False):
    from ..c0_dynamics.render import speech

    cl = None
    examples = {}
    for sp in LABELS:
        voice = None
        rows = {}
        for uid in PROMPTS:
            path = file(sp, uid)
            if not check and (not path.exists() or rebuild):
                if cl is None:
                    if read(SOURCE) != metadata(root):
                        raise ValueError("Local inputs changed")
                    cl = speakers.enrollment()
                if voice is None:
                    voice = cl.enroll(LABELS[sp], [source(sp, root)])
                build(cl, voice, sp, uid)
            info = load(sp, uid, False)
            h = pcm_hash(speech(info[0], info[1]))
            with np.load(path, allow_pickle=False) as p:
                if str(p["plan"]) != h:
                    raise ValueError("Cannot reproduce R5.2")
            a = speakers.setup(info)
            k = pcm_hash(ex.render(flow.voice(a, "moving")))
            if uid in ("label", "rain"):
                if h != fingerprint(old(sp, uid, "plan")) or k != fingerprint(
                    old(sp, uid, "moving")
                ):
                    raise ValueError("Cannot reproduce listening case")
            rows[uid] = dict(
                text=text(sp, uid),
                file=fingerprint(path),
                plan=h,
                moving=k,
                samples=info[0].n_samples,
            )
            print(sp, uid, h[:12], k[:12], flush=True)
            clean()
        examples[sp] = rows
    if check and not INDEX.exists():
        raise FileNotFoundError("No report")
    st.preserve(INDEX, dict(version=token, cases=examples))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=("record", "verify", "run", "report", "rebuild"))
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    t = tag(args.task == "record", args.root)
    print(t, flush=True)
    if args.task in ("run", "report", "rebuild"):
        cases(t, args.root, check=args.task == "report", rebuild=args.task == "rebuild")
