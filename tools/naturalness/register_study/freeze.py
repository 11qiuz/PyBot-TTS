"""Freeze only the inputs to this diagnostic before opening its evaluation branch."""

from __future__ import annotations
from datetime import datetime, timezone
import json

from ..c0_dynamics.corpus import WORKSPACE, digest, fingerprint, read, save
from .corpus import HERE, DOCS, INDEX


def lock(name, parents, modules, *, record=False, observed=False, extras=()):
    if not all(k.isidentifier() for k in (name, *modules)):
        raise ValueError("Invalid study")
    paths = [HERE / (k + ".py") for k in sorted(set(("__init__", "corpus", "freeze", *modules)))]
    paths.extend((INDEX, DOCS / (name + "-protocol.md"), *extras))
    inputs = {}
    for p in paths:
        if p.resolve() != p or not p.is_relative_to(WORKSPACE):
            raise ValueError("Unknown study file")
        inputs[p.relative_to(WORKSPACE).as_posix()] = fingerprint(p)
    data = dict(inputs=inputs, parents=parents)
    tag = digest(json.dumps(data, sort_keys=True))
    p = DOCS / (name + "-lock.json")
    if record and not p.exists():
        if observed or (DOCS / (name + ".csv")).exists():
            raise ValueError("Scores precede the lock")
        save(
            p,
            dict(utc=datetime.now(timezone.utc).isoformat(timespec="seconds"), sha256=tag, **data),
        )
    old = read(p)
    if old["sha256"] != tag or any(old[k] != v for k, v in data.items()):
        raise ValueError("Changed study " + name)
    return tag
