"""Deterministic recovery copy of the R5.1 source and evidence, without media or weights."""

from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from tools.naturalness.cyber_r3.common import REPO, WORKSPACE, read, sha
from .freeze import FOLDER, FROZEN, verify

ARCHIVE = WORKSPACE / "Downloads" / "PyBotTTS-R5.1-20261215" / "PyBotTTS-R5.1-Sources.zip"
CODE = (".py", ".html", ".cjs", ".js", ".css", ".md", ".ps1")
NOTICE = """PyBot-TTS 普通话 R5.1 本机恢复副本

请先解压到独立目录，按 SHA256.txt 校验并与工作区现状比较。不要覆盖后续修改。
工作区原有 PyBot-TTS 与 pybot_singer 两个同级目录，压缩包保留此结构。
其中包含冻结清单对应的 Python 源码、R3 至 R5.1 工具、启动器、测试、开发记录和 R5.1 评测。
它依赖原工作区的其余模块、运行环境、发音数值库、已获准使用的本地声线和评测环境。
不含录音、权重、数值库、评分缓存或 Git 数据。无须合成环境的试听材料另见 Listen.zip。
请从 PyBot-TTS/tools/naturalness/cyber_r5/README.md 开始阅读。
"""


def sources():
    verify()
    frozen = read(FROZEN)["files"]
    result = read(FOLDER / "metrics.json")
    if not result["complete"] or result["files"] != 2510:
        raise ValueError("Missing full R5.1 results")
    files = {WORKSPACE / name for name in frozen if name.endswith(".py")}
    for area in ("cyber_r3", "cyber_r4", "cyber_r5"):
        folder = REPO / "tools" / "naturalness" / area
        files.update(p for p in folder.rglob("*") if p.is_file() and p.suffix in CODE)
    files.update((REPO / "pybot_cyber_larynx" / "tests").glob("*.py"))
    files.update(FOLDER / f for f in ("README.md", "freeze.json", "metrics.json", "utterances.csv"))
    files.update(
        REPO / name
        for name in (
            "run_r4.cmd",
            "run_r5.cmd",
            "docs/cyber_r5_handoff_20261214.md",
            "docs/cyber_r5_handoff_20261215.md",
            "tools/judge/judge_cli.py",
            "tools/naturalness/zh_nat_p6_bank.py",
        )
    )
    entries = {"恢复说明.txt": NOTICE.encode("utf-8-sig")}
    for path in sorted(files):
        name = path.relative_to(WORKSPACE).as_posix()
        if path.resolve() != path or not name.startswith(("PyBot-TTS/", "pybot_singer/performance/")):
            raise ValueError(f"Unexpected source path {name}")
        payload = path.read_bytes()
        if name in frozen and sha256(payload).hexdigest() != frozen[name]:
            raise ValueError(f"Changed source {name}")
        entries[name] = payload
    return entries


def manifest(entries):
    return "".join(f"{sha256(entries[k]).hexdigest()}  {k}\n" for k in sorted(entries)).encode()


def check(path, entries):
    """Compare by name and byte content without extracting untrusted filenames."""
    with ZipFile(path) as z:
        if z.namelist() != [*sorted(entries), "SHA256.txt"]:
            raise ValueError("Unexpected, reordered or duplicate members")
        if z.read("SHA256.txt") != manifest(entries):
            raise ValueError("Source digest mismatch")
        for name, data in entries.items():
            if z.read(name) != data:
                raise ValueError(f"Content mismatch in {name}")


def build(dest, entries):
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        work = Path(tmp) / dest.name
        with ZipFile(work, "w", compression=ZIP_DEFLATED) as z:
            for name in sorted(entries):
                z.writestr(ZipInfo(name), entries[name], compress_type=ZIP_DEFLATED)
            z.writestr(ZipInfo("SHA256.txt"), manifest(entries))
        check(work, entries)
        work.replace(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true", help="Read only. Compare against the workspace.")
    args = p.parse_args()
    files = sources()
    if not args.check:
        build(ARCHIVE, files)
    check(ARCHIVE, files)
    print(f"Verified {len(files)} entries. {sha(ARCHIVE)}  {ARCHIVE.name}")
