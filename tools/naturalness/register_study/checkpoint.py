"""Audit the closed S2–W42a stage without opening any held-out recording for scoring."""

from __future__ import annotations
import argparse
from collections import Counter
import csv
from hashlib import sha256
from io import StringIO
import json
import re
import numpy as np

from ..c0_dynamics.corpus import WORKSPACE, digest, read
from ..c0_dynamics.control import clean
from ..c0_prediction import audit_audio
from . import context_pair, playlist, corpus, extended, validation, ridge_study, seeds

STATE = corpus.DOCS / "stage-w42a.json"
INDEX = corpus.DOCS / "takes.csv"
CACHES = corpus.DOCS / "local-cache.sha256"
MANIFESTS = (
    "preview timing-audio oracle-audio rime-case release-audio timing-response motion-response breath-response continuity-response posture-audio spoken-audio hum_test context-pair performance-audio new-audio pulse-audio falloff-audio interval-audio tian-audio level-audio"
).split()
AUDIO = re.compile(r"([0-9]{2})-[A-Z][A-Za-z0-9-]*[.]wav")
LAST = "0bc63cebf5d978232953a31445aa3bdf0a81a1f958cdad43190631dca600e2a7"


def hash_file(p):
    h = sha256()
    with p.open("rb") as f:
        for q in iter(lambda: f.read(1 << 20), b""):
            h.update(q)
    return h.hexdigest()


def objects(x):
    if isinstance(x, list):
        for item in x:
            yield from objects(item)
    elif isinstance(x, dict):
        if AUDIO.fullmatch(str(x.get("file", ""))):
            yield x
        else:
            for item in x.values():
                yield from objects(item)


def listing():
    return [(name, z) for name in MANIFESTS for z in objects(read(corpus.DOCS / (name + ".json")))]


def group(i, label):
    if i == 7 and label == "C0" or i == 44 or i in (8, 9) and label == "1111":
        return "同句 C0 重合成"
    if i in (8, 9, 10, 20, 21, 51):
        return "同句参数诊断"
    if i in (34, 35):
        return "文字合成的停顿对照"
    return "文字合成"


def audit_audio_files():
    records = listing()
    if [int(q["file"][:2]) for _, q in records] != list(range(1, 52)):
        raise ValueError("Missing or reordered samples")
    stream = StringIO(newline="")
    out = csv.writer(stream, lineterminator="\n")
    out.writerow(
        [
            "file",
            "take",
            "condition",
            "label",
            "start_seconds",
            "duration_seconds",
            "start_sample",
            "samples",
            "uid",
            "text",
            "manifest",
            "file_sha256",
            "input_pcm_sha256",
        ]
    )
    types = Counter()
    n = 0
    for i, (k, x) in enumerate(records, 1):
        if k in ("preview", "oracle-audio"):
            audit_audio.check(corpus.DEST, x)
        elif k == "context-pair":
            context_pair.check(corpus.DEST, x)
        else:
            playlist.check(corpus.DEST, x)
        for j, t in enumerate(x["takes"], 1):
            label = t["label"]
            kind = group(i, label)
            types[kind] += 1
            out.writerow(
                [
                    x["file"],
                    j,
                    kind,
                    label,
                    f'{t["start"]/x["sr"]:.6f}',
                    f'{t["frames"]/x["sr"]:.6f}',
                    t["start"],
                    t["frames"],
                    x["uid"],
                    x["text"],
                    k + ".json",
                    x["sha256"],
                    t["input_sha256"],
                ]
            )
        n += x["frames"]
    if sum(types.values()) != 158:
        raise ValueError("Missing takes")
    return stream.getvalue().encode("utf-8-sig"), dict(
        files=len(records),
        takes=dict(types),
        frames=n,
        seconds=n / 24000,
        rate=24000,
        bits=24,
        channels=1,
    )


def check_locks():
    roots = {}
    items = {}
    for p in sorted(corpus.DOCS.glob("*-lock.json")):
        z = read(p)
        data = {k: z[k] for k in ("inputs", "parents")}
        if digest(json.dumps(data, sort_keys=True)) != z["sha256"]:
            raise ValueError("Lock content changed " + p.name)
        for k, h in z["inputs"].items():
            if items.setdefault(k, h) != h:
                raise ValueError("Conflicting input hashes " + k)
        roots[p.stem[:-5]] = z["sha256"]
    failures = []
    for k, h in items.items():
        p = WORKSPACE / k
        if (
            p.resolve() != p
            or not p.is_relative_to(WORKSPACE)
            or not p.is_file()
            or hash_file(p) != h
        ):
            failures.append(k)
    if failures:
        raise ValueError(("Lock mismatch", failures))
    if len(roots) != 82 or ridge_study.verify() != LAST or seeds.verify() != roots["seeds"]:
        raise ValueError("Wrong research stage")
    return dict(head=LAST, count=len(roots), inputs=len(items), studies=roots)


def cache_inventory():
    data = {}
    for p in corpus.CACHE.rglob("*"):
        if "black" in p.relative_to(corpus.CACHE).parts or not p.is_file() or p.suffix == ".png":
            continue
        if p.resolve() != p:
            raise ValueError("Unexpected link")
        data[p.relative_to(WORKSPACE).as_posix()] = hash_file(p)
    return "".join(f"{data[k]}  {k}\n" for k in sorted(data)).encode("utf8")


def unopened():
    if validation.ROOT.exists() or any(
        (corpus.DOCS / (n + ".csv")).exists() for n in validation.OUTPUTS
    ):
        raise ValueError("Later evaluation present")
    for f in ("confirm_*", "long_spoken*"):
        if any(corpus.DOCS.glob(f)):
            raise ValueError("Later evaluation present")
    counts = {sp: len(corpus.rows("eval", sp)) for sp in corpus.VOICES[:3]}
    return dict(eval=counts, longcheck=len(extended.rows("longcheck")), test_scores_present=False)


def models():
    from ..c0_prediction import trees
    from . import level_fit

    model = read(level_fit.MODEL)
    files = sorted(corpus.DOCS.glob("*.npz"))
    for k, d in model["trees"].items():
        p = level_fit.path(k)
        if trees.checksum(p) != d["digest"]:
            raise ValueError("Wrong fit")
        files.append(p)
    if len(files) != 19:
        raise ValueError("Missing numerical coefficients")
    for path in files:
        with np.load(path, allow_pickle=False) as ar:
            for name in ar.files:
                x = ar[name]
                if x.dtype.kind not in "fiubU" or (
                    x.dtype.kind != "U" and not np.isfinite(x).all()
                ):
                    raise ValueError("Unexpected numerical file " + str(path))
    return files


def computed():
    sound, info = audit_audio_files()
    print("Verified listening files", info, flush=True)
    locks = check_locks()
    print("Study locks", locks["count"], "unique inputs", locks["inputs"], flush=True)
    splits = unopened()
    store = cache_inventory()
    arrays = {p.relative_to(WORKSPACE).as_posix(): hash_file(p) for p in models()}
    state = dict(
        stage="S2-W42a",
        version=corpus.VERSION,
        documents=locks,
        audio=info,
        withheld=splits,
        numerical=arrays,
        local_files=len(store.splitlines()),
        local_sha256=sha256(store).hexdigest(),
        takes_sha256=sha256(sound).hexdigest(),
    )
    stamp = (json.dumps(state, indent=1, ensure_ascii=False, allow_nan=False) + "\n").encode("utf8")
    clean()
    return {INDEX: sound, CACHES: store, STATE: stamp}


def run(record=False):
    for path, expected in computed().items():
        if record and not path.exists():
            with path.open("xb") as out:
                out.write(expected)
        if not path.is_file() or path.read_bytes() != expected:
            raise ValueError("Incorrect state " + path.name)
    print("Stage checked", STATE.name, hash_file(STATE))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--record", action="store_true")
    run(p.parse_args().record)
