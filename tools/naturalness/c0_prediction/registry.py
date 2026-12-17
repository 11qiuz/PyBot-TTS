"""Hash the code, protocol, parent snapshot and fitted numeric model arrays before scoring."""

from __future__ import annotations
from datetime import datetime, timezone
import json
from ..c0_dynamics.corpus import WORKSPACE, digest, fingerprint, read, save
from ..c0_dynamics import pulse_study
from . import corpus
from .trees import checksum


def lock(name, modules, *, record=False, observed=False, extra=(), models=()):
    if not all(x.isidentifier() for x in (name, *modules)):
        raise ValueError("Untrusted experiment path")
    parent = pulse_study.verify()
    files = [corpus.PATH, corpus.DOCS / (name + "-protocol.md"), *extra]
    files.extend(
        corpus.HERE / (module + ".py")
        for module in set(modules) | {"__init__", "registry", "corpus", "trees"}
    )
    files.extend((corpus.HERE.parent / "c0_dynamics").glob("*.py"))

    def relative(p):
        if p.resolve() != p:
            raise ValueError("Untrusted protocol dependency")
        return p.relative_to(WORKSPACE).as_posix()

    state = dict(
        parent=parent,
        inputs={relative(p): fingerprint(p) for p in sorted(set(files))},
        numeric={relative(p): checksum(p) for p in sorted(set(models))},
    )
    key = digest(json.dumps(state, sort_keys=True))
    dest = corpus.DOCS / (name + "-lock.json")
    if record and not dest.exists():
        if (
            observed
            or (corpus.DOCS / (name + ".json")).exists()
            or (corpus.DOCS / (name + ".csv")).exists()
        ):
            raise ValueError("Reserved data already observed")
        corpus.verify()
        save(
            dest,
            dict(utc=datetime.now(timezone.utc).isoformat(timespec="seconds"), sha256=key, **state),
        )
    frozen = read(dest)
    if key != frozen["sha256"] or any(frozen[k] != v for k, v in state.items()):
        raise ValueError(f"Changed protocol inputs {name}")
    return key
