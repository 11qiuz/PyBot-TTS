"""Bookkeeping for independent controls following W52d."""

from __future__ import annotations
from datetime import datetime, timezone
from functools import lru_cache
import json
from ..c0_dynamics import control
from ..c0_dynamics.corpus import REPO, WORKSPACE, digest, read, save, fingerprint
from ..register_study import corpus, stats, open_controls
from ..harmonic_study import study as hs, pitch_transfer

HERE = REPO / "tools/naturalness/source_study"
DOCS = REPO / "docs/source_study"
CACHE = WORKSPACE / ".cache/source_study"
DEST = WORKSPACE / "Downloads/PyBotTTS-Welt-Source"
STAGE = hs.DOCS / "stage-w52d.json"
PIN = "ebfd150fe5de8ec210e38723be79393b86c5a64d23d95133143cde87d8bc07dd"
SPEAKERS = pitch_transfer.SPEAKERS
preserve = hs.preserve
write = hs.write
paired = hs.paired


@lru_cache(maxsize=1)
def panel():
    return pitch_transfer.rows()


def lock(name, modules, record=False, extras=(), include_panel=True):
    if not all(k.isidentifier() for k in (name, *modules)):
        raise ValueError("Bad study name")
    if fingerprint(STAGE) != PIN or fingerprint(hs.STAGE) != hs.PIN:
        raise ValueError("Historical study changed")
    paths = [
        STAGE,
        hs.STAGE,
        corpus.INDEX,
        hs.DOCS / "pitch_transfer.json",
        DOCS / (name + "-protocol.md"),
    ]
    paths += [HERE / (k + ".py") for k in sorted(set(("__init__", "study", *modules)))]
    paths += list(extras)
    paths += list(control.INPUTS)
    for d in (
        REPO / "tools/naturalness/c0_dynamics",
        REPO / "tools/naturalness/register_study",
        hs.HERE,
        REPO / "pybot_cyber_larynx",
        WORKSPACE / "pybot_singer/performance",
    ):
        paths += sorted(d.glob("*.py"))
    if include_panel:
        paths += [open_controls.path(r) for r in panel()]
    inputs = {}
    for p in paths:
        if p.resolve() != p or not p.is_relative_to(WORKSPACE):
            raise ValueError("Unregistered path")
        inputs[p.relative_to(WORKSPACE).as_posix()] = fingerprint(p)
    token = digest(json.dumps(inputs, sort_keys=True))
    dest = DOCS / (name + "-lock.json")
    if record and not dest.exists():
        if (CACHE / name).exists() or any(
            (DOCS / (name + s)).exists() for s in (".json", ".csv")
        ):
            raise ValueError("Existing measurements")
        save(
            dest,
            dict(
                utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                sha256=token,
                inputs=inputs,
            ),
        )
    lock0 = read(dest)
    if lock0["sha256"] != token or lock0["inputs"] != inputs:
        raise ValueError("Changed study inputs " + name)
    return token


def authorized(r):
    if r not in panel() and r not in hs.panel():
        raise ValueError("Not open")


def case(job):
    r, fn, name, t, report = job
    authorized(r)
    p = CACHE / name / (r["uid"] + ".json")
    meta = dict(uid=r["uid"], sp=r["sp"], part=r["part"], source=r["source"], version=t)
    if not report and not p.exists():
        save(p, {**meta, **fn(r)})
    z = read(p)
    if any(z[k] != v for k, v in meta.items()):
        raise ValueError("Changed inputs for " + r["uid"])
    control.clean()
    return z


def run(name, t, fn, summary, workers, report, lines=None):
    rows = panel() if lines is None else lines
    data = []
    if len({r["uid"] for r in rows}) != len(rows):
        raise ValueError("Duplicates")
    for z in control.stream(case, [(r, fn, name, t, report) for r in rows], workers):
        data.append(z)
        print(z["uid"], flush=True)
    groups = {}
    for sp in SPEAKERS:
        for part in ("probe", "train"):
            batch = [
                r for r in data if r["sp"] == sp and (r["part"] == "probe") == (part == "probe")
            ]
            if batch:
                groups[sp if part == "probe" else sp + "_train"] = summary(batch)
    file = DOCS / (name + ".csv")
    write(file, stats.raw(data))
    preserve(
        DOCS / (name + ".json"),
        dict(
            version=t,
            table=fingerprint(file),
            groups=groups,
            pcm={r["uid"]: r.get("pcm", {}) for r in data},
            cases={r["uid"]: fingerprint(CACHE / name / (r["uid"] + ".json")) for r in data},
        ),
    )
    return groups
