"""Record the speech settings before the fresh 36-sentence run. Hash verification is read-only."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
from pathlib import Path

from tools.naturalness.cyber_r3.common import REPO, WORKSPACE, read, save, sha
from .corpus import FRESH, PROOF

FOLDER = REPO / "docs" / "gates" / "cyber_r5"
FROZEN = FOLDER / "freeze.json"
PROMPTS = Path(__file__).with_name("prompts.py")
LIST_HASH = "647c987ed87b58522204f7d8f1daaf3ba4a12790269a9405698cfb2cbd8ca79c"


def fingerprint():
    """Pin speech runtime, paired render settings, evaluation scripts and test inputs."""
    tools = REPO / "tools" / "naturalness"
    paths = set((REPO / "pybot_cyber_larynx").glob("*.py"))
    paths.update((tools / "zh_p9_clone").glob("*.py"))
    paths.update(tools.glob("zh_p9_trajectory*.py"))
    paths.update((WORKSPACE / "pybot_singer" / "performance").glob("*.py"))
    engine = REPO / "exp_20_pybot_larynx"
    paths.update((engine / "larynx").glob("*.py"))
    paths.update((engine / "clone").glob("*.py"))
    trajectory = engine / "samples" / "zh_nat_p9" / "trajectory"
    paths.update(trajectory.glob("exp*.py"))
    for folder in ("bz", "male"):
        paths.update(trajectory / folder / n for n in ("frames.npy", "units.npz"))
    paths.add(trajectory / "phrasing" / "train-v1.npz")
    for folder, names in (
        ("cyber_r3", ("anchors", "collect", "physics", "checks")),
        ("cyber_r4", ("corpus", "evaluate", "prompts", "say")),
        ("cyber_r5", ("corpus", "prompts", "render", "release_data")),
    ):
        paths.update(tools / folder / (name + ".py") for name in names)
    files = {}
    for p in sorted(paths):
        with p.open("rb") as stream:
            files[p.relative_to(WORKSPACE).as_posix()] = hashlib.file_digest(
                stream, "sha256"
            ).hexdigest()
    checksum = hashlib.sha256("".join(f"{k} {v}\n" for k, v in files.items()).encode()).hexdigest()
    return dict(sha256=checksum, files=files)


def verify(path=FROZEN):
    expected = read(path)
    current = fingerprint()
    if (expected["sha256"], expected["files"]) != (current["sha256"], current["files"]):
        changed = sorted(
            k
            for k in expected["files"].keys() | current["files"].keys()
            if expected["files"].get(k) != current["files"].get(k)
        )
        raise ValueError(f"Frozen speech inputs differ at {changed}")
    if sha(PROMPTS) != LIST_HASH:
        raise ValueError("The original text list differs")
    return current["sha256"]


def freeze(out=PROOF, path=FROZEN):
    if path.exists():
        return verify(path)
    if sha(PROMPTS) != LIST_HASH:
        raise ValueError("The original text list differs")
    if any(any((out / folder).glob(FRESH + "_*")) for folder in ("mf", "wavs", "checks")):
        raise ValueError("This output already contains fresh-set files. Cannot claim a pre-run freeze.")
    save(
        path,
        dict(
            frozen_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            unseen_before_render=FRESH,
            prompts_sha256=LIST_HASH,
            **fingerprint(),
        ),
    )
    return verify(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    print(freeze() if args.record else verify())
