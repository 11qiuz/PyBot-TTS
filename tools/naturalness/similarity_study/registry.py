"""Make scorer-only manifests after synthesis, without importing the synthesizer."""

from __future__ import annotations
import argparse
from collections import Counter
from pathlib import Path
import re
import numpy as np
import soundfile as sf
from . import study as st

DOC = st.REPO / "docs"
LEGACY = DOC / "register_study"
STORY = st.WORK / "Downloads/PyBotTTS-Performance/renders"
CZ = st.WORK / "Downloads/PyBotTTS-Coda/renders"
PANELS = ("main", "bank", "contexts")
VOICES = (*st.SP, *st.OTHER)
TARGETS = (*st.SP, "one", "native12")
BASE = ("r52", "moving", "read", "stage")
FOCUS = ("dev10", "fresh12")
PITCH = ("down", "up")
SEED = ("seedA", "seedB")
ACT = ("soft", "relief", "contained", "call", "tear", "urgent", "serious")
MARGINS = ("prompt", "ind", "f5ref", "extra")
EXTRAS = {
    "inward": "zhuang-touch_low-off",
    "outward": "zhuang-touch-off",
    "warn": "cue-welt-back-flow",
}
CORPORA = ("dev10", "fresh12", "conversation16", "new24", "room24", "window36", "story40")


def resolve(record):
    name = record["file"]
    if name.startswith("@"):
        return st.local_path(name[1:])
    return st.checked(st.WORK, name)


def verify(entry):
    p = resolve(entry)
    if st.sha(p) != entry["sha256"]:
        raise ValueError("Changed stimulus " + entry["id"])
    info = sf.info(p)
    if info.channels != 1 or info.frames != entry["frames"] or info.samplerate != entry["sr"]:
        raise ValueError("Unexpected audio layout")
    return p


def take(panel, target, corpus, uid, arm, text, path, h, **metadata):
    speaker = "welt" if target in ("native12", "one") else target
    if speaker not in VOICES or not all(
        label.isidentifier() for label in (panel, corpus, uid, arm)
    ):
        raise ValueError((panel, corpus, uid, arm))
    name = "/".join((panel, target, corpus, uid, arm))
    if path.is_relative_to(st.WORK):
        location = st.rel(path)
    elif path == st.local_path(speaker):
        location = "@" + speaker
    else:
        raise ValueError("Unexpected reference")
    info = sf.info(path)
    r = dict(
        panel=panel,
        sp=speaker,
        target=target,
        corpus=corpus,
        uid=uid,
        arm=arm,
        text=text,
        id=name,
        file=location,
        sha256=h,
        sr=info.samplerate,
        frames=info.frames,
        **metadata,
    )
    verify(r)
    if panel != "real" and (not text or info.samplerate != 24000):
        raise ValueError("Missing text or rate")
    return r


def ref_rows():
    P = st.read(st.P9)["targets"]
    audit = st.read(st.R52 / "checks/dev10_Calibrated.json")["reference_sha256"]
    used = set()
    for sp in ("welt", *st.OTHER):
        d = P[sp]
        if d["split"] != "dev":
            raise ValueError("Non-development reference")
        prompt = d["ref_tiers"]["30s"]["clips"]
        known = {x["sha256"] for x in prompt}
        ind = [r for r in d["eval_real"] if r["sha256"] not in known]
        extra = []
        f5 = []
        if sp == "welt":
            more = st.read(LEGACY / "longer.json")["items"]
            extra = [
                dict(wav=str(st.REPO / v["file"]), sha256=v["source"])
                for v in more
                if v["part"] == "more"
            ]
            prompt5 = d["f5_prompt"]
            if prompt5["id"] != st.read(st.F5 / "manifest.json")["targets"][sp]["ref_id"]:
                raise ValueError("F5 prompt mismatch")
            f5 = [prompt5]
        for b, (role, g) in enumerate(zip(MARGINS, (prompt, ind, f5, extra), strict=True)):
            if b < 2 and [v["sha256"] for v in g] != audit.get(sp + f"_{b}", []):
                raise ValueError("Reference enrollment order changed")
            for i, src in enumerate(g):
                h = src["sha256"]
                if h in used:
                    raise ValueError("Repeat reference")
                used.add(h)
                yield take("real", sp, "human", f"clip{i:02d}", role, "", Path(src["wav"]), h)
    for sp, v in st.read(st.LOCAL).items():
        if sp not in st.SP[1:] or v["sha256"] in used:
            raise ValueError("Local prompt")
        used.add(v["sha256"])
        yield take("real", sp, "human", "clip00", "prompt", "", st.local_path(sp), v["sha256"])


def published():
    for name in CORPORA:
        for r in st.read(st.R52 / "mf" / (name + "_Calibrated.json")):
            if r["sp"] != "welt":
                continue
            if (
                r["version"] != st.OLD
                or r["corpus"] != name
                or st.sha(st.checked(st.R52, r["wav"])) != r["sha256"]
            ):
                raise ValueError("Archive changed")
            yield r


def historical():
    rows = [r for r in st.read(st.R3 / "anchors_manifest.json")["F5_Direct"] if r["sp"] == "welt"]
    published_dev = [r for r in published() if r["corpus"] == "dev10"]
    orig = st.read(st.F5 / "manifest.json")
    files = {
        d["id"]: d
        for d in orig["records"]
        if d["target"] == "welt" and d["split_kind"] == "dev10"
    }
    if len(rows) != 10 or len(files) != 10 or orig["model"] != "F5TTS_v1_Base":
        raise ValueError("Unexpected archived F5 list")
    for r, s in zip(rows, published_dev, strict=True):
        uid = r["uid"]
        f = files[uid]
        if (
            uid != s["uid"]
            or r["text"] != s["text"]
            or not f["sanity_ok"]
            or re.sub("[^一-鿿]", "", f["text"]) != re.sub("[^一-鿿]", "", s["text"])
        ):
            raise ValueError("F5 text mismatch")
        p = st.checked(st.R3, r["wav"])
        src = st.checked(st.F5, f["wav"])
        x, sr = sf.read(p)
        y, rate = sf.read(src)
        if sr != rate or len(x) != len(y):
            raise ValueError("F5 timing mismatch")
        rho = float(np.corrcoef(x, y)[0, 1])
        if rho < 0.999999 or not np.isfinite(rho):
            raise ValueError("Unclear F5 provenance")
        yield take(
            "main",
            "welt",
            "dev10",
            uid,
            "f5",
            r["text"],
            p,
            r["sha256"],
            raw=st.rel(src),
            raw_sha256=st.sha(src),
            correlation=rho,
        )


def case(target, r, panel="main", index=None):
    uid = r["uid"]
    folder = "synthesis" if panel == "main" else "bank"
    root = st.CACHE / folder / target / uid
    rec = root / "record.json"
    meta = st.read(rec)
    if index is not None and (
        st.sha(rec) != index["cases"][target + "_" + uid] or meta["version"] != index["version"]
    ):
        raise ValueError("Unregistered record")
    d = meta["case"] if panel == "main" else meta
    if d["target"] != target or d["row"] != r:
        raise ValueError("Wrong voice or prompt")
    corpus = r["corpus"] if panel == "main" else "bank500"
    arms = BASE if panel == "main" else ("r52", "read")
    if target in st.SP and corpus in FOCUS:
        arms = (*arms, *PITCH, *ACT, *SEED)
    if set(d["arms"]) != set(arms):
        raise ValueError("Missing arm")
    for arm in arms:
        q = d["arms"][arm]
        if "error" in q:
            yield dict(
                error=q["error"], panel=panel, target=target, uid=uid, arm=arm, corpus=corpus
            )
            continue
        if arm == "r52" and target == "welt" and panel == "main" and q["sha256"] != r["prior"]:
            raise ValueError("Welt old result mismatch")
        p = root / (arm + ".wav")
        if "receipt" in q and st.sha(p.with_suffix(".json")) != q["receipt"]:
            raise ValueError("Receipt mismatch")
        extra = {}
        if panel == "bank":
            extra = {k: r[k] for k in ("train_id", "train_text", "registry")}
        out = take(
            panel,
            target,
            corpus,
            uid,
            arm,
            r["text"],
            p,
            q["sha256"],
            seed=q.get("seed", r["seed"]),
            **extra,
        )
        if out["frames"] != q["frames"]:
            raise ValueError("Frame mismatch")
        yield out


def field(r):
    return dict(
        uid=r["uid"], seed=r["seed"], text=r["text"], corpus=r["corpus"], prior=r["sha256"]
    )


def main_rows():
    index = st.read(st.DOCS / "synthesis.json")
    if (
        index["version"] != st.read(st.DOCS / "synthesis-lock.json")["sha256"]
        or len(index["cases"]) != 506
    ):
        raise ValueError("Synthesis lock")
    yield from historical()
    for r in published():
        for target in TARGETS:
            if target not in st.SP and r["corpus"] != "dev10":
                continue
            yield from case(target, field(r), index=index)


def bank_rows():
    index = st.read(st.DOCS / "bank.json")
    if (
        index["version"] != st.read(st.DOCS / "bank-lock.json")["sha256"]
        or index["inputs"] != st.sha(st.DOCS / "bank-input.json")
        or len(index["cases"]) != 1000
    ):
        raise ValueError("Bank lock")
    for r in st.read(st.DOCS / "bank-input.json")["rows"]:
        extra = {k: r[k] for k in ("train_id", "train_text", "registry")}
        yield take(
            "bank",
            "welt",
            "bank500",
            r["uid"],
            "f5",
            r["manifest_text"],
            st.checked(st.WORK, r["f5"]),
            r["f5_sha"],
            **extra,
        )
        for target in ("welt", "one"):
            yield from case(target, r, "bank", index)


def context_rows():
    index = st.read(st.DOCS / "context.json")
    if index["version"] != st.read(st.DOCS / "context-lock.json")["sha256"]:
        raise ValueError("Context lock")
    for sp, rows in index["data"].items():
        for key, r in rows.items():
            for m, v in r["arms"].items():
                yield take(
                    "contexts",
                    sp,
                    "revisit",
                    key,
                    m,
                    r["text"],
                    st.checked(st.WORK, v["file"]),
                    v["sha256"],
                    seed=r["seed"],
                )
    for ident, v in st.read(DOC / "coda_study/scenes.json")["cases"].items():
        sp, key = ident.split("_")
        for arm, z in v.items():
            if arm in ("base", "neutral"):
                let = index["data"][sp][key]["arms"]["performed" if arm == "base" else "neutral"]
                if let["sha256"] != z["pcm"]:
                    raise ValueError("Incorrect scene link")
                continue
            f = CZ / (sp + "-" + key + "-" + arm + ".wav")
            d = st.read(f.with_suffix(".json"))
            if st.sha(f.with_suffix(".json")) != z["receipt"]:
                raise ValueError("Diagnostic receipt")
            yield take(
                "contexts", sp, "revisit", key, arm, d["text"], f, z["pcm"], seed=d["seed"]
            )
    for arm, name in EXTRAS.items():
        f = STORY / (name + ".wav")
        d = st.read(f.with_suffix(".json"))
        who, key = ("welt", "back") if arm == "warn" else ("zhuang", "touch")
        yield take("contexts", who, "past", key, arm, d["text"], f, d["sha256"], seed=d["seed"])
    f = st.WORK / "Downloads/PyBotTTS-Welt-Harmonics/renders/moving-45b2a2884ab7.wav"
    h = st.read(DOC / "harmonic_study/stage-w52d.json")["snapshot"][st.rel(f)]
    previous = st.read(DOC / "harmonic_study/rain.json")
    new = index["data"]["welt"]["star"]
    if (
        previous["sha256"] != h
        or new["text"] != previous["text"]
        or new["seed"] != previous["seed"]
        or new["arms"]["moving"]["sha256"] != h
        or previous["frames"] != sf.info(f).frames
    ):
        raise ValueError("W52d long text was not replicated")
    yield take(
        "contexts",
        "welt",
        "past",
        "star",
        "moving",
        previous["text"],
        f,
        h,
        seed=previous["seed"],
    )
    for sp in st.SP[1:]:
        for uid, key, second in (("label", "label", "标注句"), ("rain", "star", "新句")):
            v = st.read(DOC / "source_study/local.json")["cases"][sp][uid]
            for arm, m in (("plan", "R52"), ("moving", "动态")):
                f = (
                    st.WORK
                    / "Downloads/双声线试听-1217"
                    / (st.NAMES[sp] + "-" + second + "-" + m + ".wav")
                )
                yield take(
                    "contexts",
                    sp,
                    "past",
                    key,
                    "r52" if arm == "plan" else arm,
                    v["text"],
                    f,
                    v[arm],
                    seed=6391,
                )


SOURCES = dict(main=main_rows, bank=bank_rows, contexts=context_rows)
REFS = st.DOCS / "ref.json"


def path(panel):
    if panel not in PANELS:
        raise ValueError("Invalid panel")
    return st.DOCS / (panel + "-stimuli.json")


def catalog(panel):
    refs = list(ref_rows())
    if len(refs) != 98 or len(set(v["sha256"] for v in refs)) != len(refs):
        raise ValueError("Incomplete anchors")
    payload = list(SOURCES[panel]())
    samples = [r for r in payload if "error" not in r]
    failures = [r for r in payload if "error" in r]
    keys = [r["id"] for r in samples]
    unique = {}
    for r in samples:
        label = (r["sp"], re.sub(r"[^一-鿿0-9]", "", r["text"]))
        if unique.setdefault(r["sha256"], label) != label:
            raise ValueError("Conflicting text or speaker for one waveform")
    if (
        len(set(keys)) != len(keys)
        or not keys
        or set(r["sha256"] for r in samples) & set(r["sha256"] for r in refs)
    ):
        raise ValueError("Duplicate IDs or replay")
    if panel in ("main", "bank") and len(payload) != {"main": 2760, "bank": 2500}[panel]:
        raise ValueError("Unexpected number of inputs")
    st.save(REFS, refs)
    st.save(path(panel), dict(anchors=st.sha(REFS), rows=samples, failures=failures))
    print(
        panel,
        "valid",
        len(keys),
        "failures",
        len(failures),
        "unique hashes",
        len({r["sha256"] for r in samples}),
        flush=True,
    )


def inputs(panel):
    d = st.read(path(panel))
    if d["anchors"] != st.sha(REFS):
        raise ValueError("Different reference sets")
    return st.read(REFS) + d["rows"]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("panel", choices=(*PANELS, "probe"))
    k = p.parse_args().panel
    if k == "probe":
        print(Counter((r["sp"], r["arm"]) for r in ref_rows()))
        print("F5 archive", len(list(historical())))
    else:
        catalog(k)
