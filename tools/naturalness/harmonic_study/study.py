"""Shared experiment bookkeeping for W42b onward, isolated from the W42a bundle."""

from __future__ import annotations
from datetime import datetime, timezone
from functools import lru_cache
import json
import numpy as np

from ..c0_dynamics.control import clean, stream
from ..c0_dynamics.corpus import REPO, WORKSPACE, digest, fingerprint, read, save
from ..register_study import corpus, matching, extended, stats

HERE = REPO / "tools/naturalness/harmonic_study"
DOCS = REPO / "docs/harmonic_study"
CACHE = WORKSPACE / ".cache/harmonic_study"
DEST = WORKSPACE / "Downloads/PyBotTTS-Welt-Harmonics"
STAGE = corpus.DOCS / "stage-w42a.json"
PIN = "70bc40bb9ef99a15393f98166d5550d0cff44cbec9555f3aa22f88f59a93b7fa"
RIDGE = corpus.DOCS / "ridge_study.json"


@lru_cache(maxsize=1)
def panel():
    a = matching.train_rows()
    b = corpus.rows("probe", "welt")
    result = a + b
    if (len(a), len(b)) != (36, 7) or len({x["uid"] for x in result}) != 43:
        raise ValueError("Changed open panel")
    if any(r["part"] not in ("enroll", "more", "probe") or r["sp"] != "welt" for r in result):
        raise ValueError("Only open Welt material is allowed")
    return result


def utterance(r):
    if r not in panel():
        raise ValueError("This is not an open case")
    c = corpus.load(r)
    w, b = extended.plan(r)
    clean()
    return c, r["seed"], w, b


def preserve(path, data):
    if not path.exists():
        save(path, data)
    if read(path) != json.loads(json.dumps(data, allow_nan=False)):
        raise ValueError(f"Conflicting record {path}")


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with path.open("xb") as f:
            f.write(data)
    if path.read_bytes() != data:
        raise ValueError(f"Conflicting file {path}")


def lock(name, modules, record=False, extras=()):
    if not all(k.isidentifier() for k in (name, *modules)):
        raise ValueError("Invalid study")
    if fingerprint(STAGE) != PIN or read(STAGE)["documents"]["head"] != read(RIDGE)["version"]:
        raise ValueError("Wrong historical snapshot")
    paths = [STAGE, RIDGE, corpus.INDEX, extended.INDEX, DOCS / (name + "-protocol.md")]
    paths += [HERE / (k + ".py") for k in sorted(set(("__init__", "study", *modules)))]
    paths += list(extras)
    # All historical study modules, numerical fits, text controls and manifests are
    # fixed. The stage digest also records the verification of the earlier locks.
    paths += sorted(corpus.HERE.glob("*.py"))
    paths += sorted(corpus.DOCS.glob("*.npz"))
    paths += [corpus.path(r) for r in panel()]
    inputs = {}
    for p in paths:
        if p.resolve() != p or not p.is_relative_to(WORKSPACE):
            raise ValueError(p)
        inputs[p.relative_to(WORKSPACE).as_posix()] = fingerprint(p)
    tag = digest(json.dumps(inputs, sort_keys=True))
    dest = DOCS / (name + "-lock.json")
    if record and not dest.exists():
        if (CACHE / name).exists() or any(
            (DOCS / (name + s)).exists() for s in (".csv", ".json")
        ):
            raise ValueError("Observations precede protocol")
        save(
            dest,
            dict(
                utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                sha256=tag,
                inputs=inputs,
            ),
        )
    data = read(dest)
    if data["sha256"] != tag or data["inputs"] != inputs:
        raise ValueError("Study input changed " + name)
    return tag


def groups(data):
    if len({v["uid"] for v in data}) != len(data):
        raise ValueError("Duplicate items")
    for key, probe in (("train", False), ("probe", True)):
        rows = [a for a in data if (a["part"] == "probe") == probe]
        if rows:
            yield key, rows


def case(job):
    fn, name, tag, r, report = job
    if r not in panel():
        raise ValueError("Closed group")
    target = CACHE / name / (r["uid"] + ".json")
    meta = dict(version=tag, uid=r["uid"], source=r["source"], sp=r["sp"], part=r["part"])
    if not report and not target.exists():
        save(target, {**meta, **fn(r)})
    z = read(target)
    if any(z[k] != v for k, v in meta.items()):
        raise ValueError(f"Different inputs at {target}")
    clean()
    return z


def run(name, tag, fn, summarize, workers=1, report=False, rows=None):
    pool = panel() if rows is None else rows
    data = []
    for v in stream(case, [(fn, name, tag, r, report) for r in pool], workers):
        data.append(v)
        print(len(data), v["uid"], flush=True)
    out = {k: summarize(g) for k, g in groups(data)}
    table = DOCS / (name + ".csv")
    write(table, stats.raw(data))
    preserve(
        DOCS / (name + ".json"),
        dict(
            version=tag,
            table=fingerprint(table),
            groups=out,
            pcm={a["uid"]: a["pcm"] for a in data},
            cases={a["uid"]: fingerprint(CACHE / name / (a["uid"] + ".json")) for a in data},
        ),
    )
    clean()
    return out


def paired(rows, values, m=1):
    part = [r["part"] for r in rows]
    labels = list(dict.fromkeys(part))
    sizes = tuple(part.count(k) for k in labels)
    order = [j for k in labels for j, v in enumerate(part) if v == k]
    return stats.summarize(np.asarray(values)[order], sizes, m)
