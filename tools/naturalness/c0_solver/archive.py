"""Small supplement. Keep the verified P6 archive and its contents unchanged."""

from __future__ import annotations
import argparse
from pathlib import Path

from ..cyber_r5.bundle import build, check
from ..c0_dynamics.corpus import WORKSPACE, fingerprint
from ..c0_prediction.recovery import checksum, parse
from . import audit, diagnostics, listen, plots
from .corpus import HERE, DOCS, DEST, PARENT, SHA

PATH = DEST / "PyBotTTS-C0-Solver.zip"
NOTE = f"""2026-12-16   PyBot-TTS   S1 求解器核验补充

本包仅含增量。请保留上阶段的 {PARENT.name}
SHA-256  {SHA}
本包与上阶段按同一工作区根目录保存相对路径，各自附有 SHA256.txt。
两期分别解压并逐件核对后，可在独立副本中合并 PyBot-TTS 和 Downloads 目录。
原文件请保留，不要覆盖其他研究或本机环境。运行锁校验还需保留上阶段 ZIP，
放在 Downloads/PyBotTTS-C0-Prediction 目录中。

研究结果    PyBot-TTS/docs/c0_solver/README.md
复现说明    PyBot-TTS/tools/naturalness/c0_solver/README.md
试听文件    Downloads/PyBotTTS-C0-Solver
前两个是同次发音的分析重合成。后三个只有文字指令，均没有真人波形回放。
不含原始录音、逐帧控制库、神经模型、源信号残差、真人逐帧相位或 Git 目录。
"""


def entries():
    tag = audit.validate()
    files = listen.audit(tag) + plots.validate() + diagnostics.validate()
    files.extend(sorted(HERE.glob("*.py")))
    files.extend(
        [
            HERE / "README.md",
            DOCS / "README.md",
            DOCS / "solver-lock.json",
            DOCS / "solver-protocol.md",
        ]
    )
    files.extend(
        [
            DOCS / (prefix + suffix)
            for prefix in ("real", "positive")
            for suffix in (".csv", ".json")
        ]
    )
    data = {"S1恢复说明.txt": NOTE.encode("utf-8-sig")}
    for src in files:
        if (
            src.resolve() != src
            or not src.is_file()
            or not src.is_relative_to(WORKSPACE)
            or not any(src.is_relative_to(k) for k in (DOCS, HERE, DEST))
        ):
            raise ValueError("Unexpected S1 path")
        name = src.relative_to(WORKSPACE).as_posix()
        if name in data:
            raise ValueError("Reused filename")
        data[name] = src.read_bytes()
    return data


def portable(path):
    from zipfile import ZipFile

    path = Path(path)
    with ZipFile(path) as z:
        expected = parse(z.read("SHA256.txt"))
        if z.namelist() != [*expected, "SHA256.txt"]:
            raise ValueError("Unexpected supplemental archive inventory")
        for k, v in expected.items():
            with z.open(k) as f:
                if checksum(f) != v:
                    raise ValueError("Checksum mismatch " + k)
    return len(expected)


def run(check_only):
    data = entries()
    if not check_only and not PATH.exists():
        build(PATH, data)
    check(PATH, data)
    if portable(PATH) != len(data):
        raise ValueError("Wrong file count")
    digest = fingerprint(PATH)
    stamp = PATH.with_suffix(".zip.sha256")
    content = f"{digest}  {PATH.name}\n"
    if not check_only and not stamp.exists():
        with stamp.open("x", encoding="ascii", newline="\n") as f:
            f.write(content)
    if stamp.read_text(encoding="ascii") != content:
        raise ValueError("Wrong external digest")
    print(len(data), PATH.stat().st_size, digest, PATH.name)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    run(p.parse_args().check)
