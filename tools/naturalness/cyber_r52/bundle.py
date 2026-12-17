"""Keep verified R5.2 code and evidence independently of the large audio caches."""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from hashlib import sha256
from pathlib import Path

from tools.naturalness.cyber_r3.common import REPO, WORKSPACE, read, sha
from tools.naturalness.cyber_r5.bundle import CODE, build, check, sources as prior_sources
from .corpus import OUT
from .freeze import FOLDER, FROZEN, SCRIPTS, verify
from .stories import DELIVERY

ARCHIVE = DELIVERY / "PyBotTTS-R5.2-Sources.zip"
CHECKPOINT = OUT / "PyBotTTS-R5.2-Checkpoint.zip"
NOTICE = """PyBot-TTS 普通话 R5.2 本机恢复副本

请解压到独立目录，按 SHA256.txt 核对，再与工作区比较。请保留现有修改。
工作区的 PyBot-TTS 和 pybot_singer 是同级目录。包内保留这两个目录下相关源文件的相对路径。
从 PyBot-TTS/docs/cyber_r52_handoff_20261215.md 开始阅读。
运行还依赖原工作区的其余模块、Python 环境、已批准的声学库、开发声线及独立评分环境。
压缩包不含原录音、数值语音库、模型、Git 数据或评分缓存。试听见另存的 Listen.zip。
"""


def validate_evidence(folder, version):
    result = read(folder / "metrics.json")
    if (result["complete"], result["version"], result["files"]) != (True, version, 2794):
        raise ValueError("Missing or stale R5.2 report")

    def rows(name):
        with (folder / name).open(encoding="utf-8-sig", newline="") as f:
            yield from csv.DictReader(f)

    def key(r):
        return r["corpus"], r["variant"], r["sp"], r["uid"], r["sha256"]

    records, counts, errors, extended = {}, Counter(), Counter(), 0
    for r in rows("utterances.csv"):
        name = r["corpus"] + "_" + r["variant"]
        if key(r) in records or len(r["sha256"]) != 64:
            raise ValueError("Duplicate or invalid evidence")
        counts[name] += 1
        extended += bool(r["UTMOSv2"])
        records[key(r)] = int(r["edits"])
        errors[name] += records[key(r)]
    if len(records) != 2794 or extended != 1094 or set(counts) != set(result["groups"]):
        raise ValueError("Incomplete per-utterance measurements")
    for name, group in result["groups"].items():
        if (counts[name], errors[name]) != (group["count"], group["edits"]):
            raise ValueError(f"Inconsistent group {name}")
    details = Counter(key(r) for r in rows("edits.csv"))
    if details != Counter(records):
        raise ValueError("Inconsistent ASR edit details")


def sources(checkpoint=False):
    version = verify()
    digest = read(FROZEN)["files"]
    entries = prior_sources()
    suffix = (
        "此包是评测完成前的源码快照，未含 R5.2 正式评测。\n"
        if checkpoint
        else "含 R5.2 正式逐条评测和汇总。\n"
    )
    entries["恢复说明.txt"] = (NOTICE + suffix).encode("utf-8-sig")
    paths = {WORKSPACE / name for name in digest}
    paths.update(p for p in SCRIPTS.rglob("*") if p.is_file() and p.suffix in CODE)
    paths.update([REPO / "run_r52.cmd", REPO / "docs/cyber_r52_handoff_20261215.md", FROZEN])
    if not checkpoint:
        validate_evidence(FOLDER, version)
        paths.update(
            FOLDER / name for name in ("README.md", "metrics.json", "edits.csv", "utterances.csv")
        )
    for path in sorted(paths):
        name = path.relative_to(WORKSPACE).as_posix()
        if path.resolve() != path or not path.is_relative_to(REPO) or ".." in Path(name).parts:
            raise ValueError(f"Unexpected path {name}")
        payload = path.read_bytes()
        if name in digest and sha256(payload).hexdigest() != digest[name]:
            raise ValueError(f"Changed frozen file {name}")
        if entries.setdefault(name, payload) != payload:
            raise ValueError(f"Conflicting file {name}")
    return entries


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    dest = CHECKPOINT if args.checkpoint else ARCHIVE
    entries = sources(args.checkpoint)
    if not args.check:
        build(dest, entries)
    check(dest, entries)
    print(f"Verified {len(entries)} files. {sha(dest)}  {dest.name}")
