"""Append-only solver audit after P6. All utterances are deliberately reused."""

from datetime import datetime, timezone
import json

from ..c0_dynamics.corpus import REPO, WORKSPACE, fingerprint, digest, read, save
from ..c0_prediction import extension, order_study, corpus
from ..c0_prediction.recovery import validate

DOCS = REPO / "docs/c0_solver"
HERE = REPO / "tools/naturalness/c0_solver"
CACHE = WORKSPACE / ".cache/c0_solver"
DEST = WORKSPACE / "Downloads/PyBotTTS-C0-Solver"
FROZEN = DOCS / "solver-lock.json"
PARENT = corpus.DEST / "PyBotTTS-C0-Prediction.zip"
SHA = "cdefa620ca31eb2180a55dcaff4badd8a1e6cc57c4cdc8b487b1602c8e30f1f4"


def rows():
    return extension.rows("follow")


def path(row):
    return CACHE / "trial" / (row["uid"] + ".json")


def verify(record=False):
    parent = order_study.verify()
    if validate(PARENT, SHA) != (SHA, 915):
        raise ValueError("Prior archive changed")
    paths = [HERE / name for name in ("__init__.py", "corpus.py", "study.py", "solver.py")]
    paths.extend(
        [DOCS / "solver-protocol.md", corpus.DOCS / "order.csv", corpus.HERE / "recovery.py"]
    )
    data = dict(
        parent=parent,
        zip=SHA,
        inputs={p.relative_to(WORKSPACE).as_posix(): fingerprint(p) for p in paths},
    )
    tag = digest(json.dumps(data, sort_keys=True))
    if record and not FROZEN.exists():
        if any(path(r).exists() for r in rows()) or any(DOCS.glob("*.csv")):
            raise ValueError("Trials precede lock")
        save(
            FROZEN,
            dict(utc=datetime.now(timezone.utc).isoformat(timespec="seconds"), sha256=tag, **data),
        )
    old = read(FROZEN)
    if tag != old["sha256"] or any(old[k] != v for k, v in data.items()):
        raise ValueError("Solver audit inputs changed")
    return tag
