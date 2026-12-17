"""Additive protocol records for mechanism tests outside the factorial experiment."""

from __future__ import annotations
from datetime import datetime, timezone
from pathlib import Path
from .corpus import DOCS, REPO, digest, fingerprint, save, read


def lock(name, modules, extra=(), *, record=False, started=False):
    from .register import verify

    if not name.isidentifier() or not all(m.isidentifier() for m in modules):
        raise ValueError("Invalid study name")
    main = verify()
    items = [Path(__file__).parent / (m + ".py") for m in (*modules, "study_lock")]
    items.extend([DOCS / (name + "-protocol.md"), *extra])
    inputs = {p.relative_to(REPO).as_posix(): fingerprint(p) for p in items}
    summary = digest(main + "".join(f"{k} {v}\n" for k, v in sorted(inputs.items())))
    dest = DOCS / (name + "-lock.json")
    spec = dict(sha256=summary, base=main, inputs=inputs)
    if record and not dest.exists():
        if started:
            raise ValueError("Analysis already started")
        save(dest, dict(utc=datetime.now(timezone.utc).isoformat(timespec="seconds"), **spec))
    obj = read(dest)
    if any(obj[k] != v for k, v in spec.items()):
        raise ValueError(f"Changed study inputs {name}")
    return summary
