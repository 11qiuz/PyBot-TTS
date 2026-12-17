"""Record the analysis code and input grid once, before the main C0 interventions."""

from __future__ import annotations
import argparse
from datetime import datetime, timezone
from pathlib import Path

from tools.naturalness.cyber_r52.freeze import verify as verify_r52

from .corpus import DOCS, REPO, LIST, EXP, read, save, fingerprint, inventory, digest
from .trials import ROOT, ID, TRIALS
from .control import INPUTS

LOCK = DOCS / "factorial-lock.json"
FILES = (
    "__init__",
    "control",
    "corpus",
    "render",
    "features",
    "intervention",
    "stats",
    "trials",
    "factor_report",
    "register",
)


def current():
    version = verify_r52()
    base = Path(__file__).parent
    files = [base / f"{name}.py" for name in FILES]
    files.extend([LIST, DOCS / "protocol.md", DOCS / "history.md", *INPUTS, EXP / "__init__.py"])
    names = {f.relative_to(REPO).as_posix(): fingerprint(f) for f in files}
    fingerprint_id = digest(version + ID + "".join(f"{k} {v}\n" for k, v in sorted(names.items())))
    return dict(
        sha256=fingerprint_id, r52=version, id=ID, files=names, arms=[t.name for t in TRIALS]
    )


def verify():
    state = read(LOCK)
    if any(state[k] != v for k, v in current().items()):
        raise ValueError("Locked intervention or measurement inputs have changed")
    return state["sha256"]


def record():
    if not LOCK.exists():
        if any(
            list(ROOT.parent.glob("*/" + r["uid"] + ".npz"))
            for r in inventory()
            if r["fold"] == "test"
        ):
            raise ValueError("Found earlier factorial trials on the reserved block")
        save(LOCK, dict(utc=datetime.now(timezone.utc).isoformat(timespec="seconds"), **current()))
    return verify()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--record", action="store_true")
    print(record() if p.parse_args().record else verify())
