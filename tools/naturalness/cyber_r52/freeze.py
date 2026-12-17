"""Pin all new speech inputs, in addition to the verified R5.1 snapshot."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
from pathlib import Path

from tools.naturalness.cyber_r3.common import REPO, WORKSPACE, read, save, sha
from tools.naturalness.cyber_r5.freeze import verify as verify_previous
from .corpus import FRESH, OUT, check_prompts

FOLDER = REPO / "docs" / "gates" / "cyber_r52"
FROZEN = FOLDER / "freeze.json"
SCRIPTS = Path(__file__).parent
PROMPTS = SCRIPTS / "prompts.py"
LIST_HASH = "0ce3c633c24d9d850275a092f88491fe1bb1c3f0fd7985e34faa173c4dd4fc3a"


def fingerprint():
    digest = verify_previous()
    if sha(PROMPTS) != LIST_HASH:
        raise ValueError("The prospective prompt list has changed")
    check_prompts()
    paths = set((REPO / "pybot_cyber_larynx" / "mandarin").glob("*.py"))
    names = ("prompts", "corpus", "render", "duet", "examples", "run")
    paths.update(SCRIPTS / (name + ".py") for name in names)
    paths.update(SCRIPTS.parent / "cyber_r5" / (name + ".py") for name in ("run", "freeze"))
    paths.add(SCRIPTS.parent / "cyber_r4" / "run.py")
    files = {p.relative_to(WORKSPACE).as_posix(): sha(p) for p in sorted(paths)}
    entries = "".join(f"{key} {value}\n" for key, value in files.items())
    version = hashlib.sha256((digest + "\n" + entries).encode()).hexdigest()
    return dict(sha256=version, r51_sha256=digest, files=files)


def verify(path=FROZEN):
    expected = read(path)
    current = fingerprint()
    if any(expected[k] != v for k, v in current.items()):
        changed = sorted(
            name
            for name in current["files"].keys() | expected["files"].keys()
            if current["files"].get(name) != expected["files"].get(name)
        )
        raise ValueError(f"Speech inputs no longer match the frozen version {changed}")
    return current["sha256"]


def record(out=OUT, path=FROZEN):
    if path.exists():
        return verify(path)
    for folder in ("partial", "wavs", "mf", "checks"):
        if any((out / folder).glob(FRESH + "_*")):
            raise ValueError("Prospective audio may already exist in this output")
    frozen = fingerprint()
    save(
        path,
        dict(
            frozen_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            unseen_before_render=FRESH,
            prompts_sha256=LIST_HASH,
            **frozen,
        ),
    )
    return verify(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    print(record() if args.record else verify())
