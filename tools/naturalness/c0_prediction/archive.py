"""Deterministic research recovery bundle. No raw recording, phase, or frame database."""

from __future__ import annotations
import argparse
from io import BytesIO
from hashlib import sha256
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from ..cyber_r5.bundle import build, check, manifest
from ..cyber_r52 import bundle as r52
from ..c0_dynamics import archive as previous
from ..c0_dynamics.corpus import WORKSPACE, fingerprint
from . import cycle_fit, depth, moments, recovery, support, trees, verify
from .corpus import DEST, DOCS, HERE, CACHE

PATH = DEST / "PyBotTTS-C0-Prediction.zip"
R52_SHA = "60d68c046974d2608da908b3a608e90eb58f1cb7ccb7c4a6d951a9259ad8d890"
PARENT = "eef2e98d03b1413faf79e9bca61cac4afd235b9768d30332dc3d5b4ad6978872"
NOTE = """PyBot-TTS 纯参数上限研究，2026-12-16。

请先核对包外的 SHA-256，解压到独立目录，按 SHA256.txt 核对内容。请勿直接覆盖之后的工作区。
snapshots 保留前两期包内的文件摘要，两份恢复说明在合包时分别改名。
从 PyBot-TTS/docs/c0_prediction/README.md 开始，复核和命令在
PyBot-TTS/tools/naturalness/c0_prediction/README.md。
新句盲听在 Downloads/PyBotTTS-C0-Prediction/Pairs，听后再看 answers.json。
普通合成与 C0 重合成分开标注。所有音频都是参数生成的示例。
另含 R5.2 的源码和评测证据，以及前一期 C0 研究。参见 R52恢复说明.txt 和 前期恢复说明.txt。
不含原录、逐帧参数库、原始相位、残差、神经模型或 Git 数据。
.cache 仅含汇总校准值、树和矩阵。保留这些相对路径可避免重新拟合。
这是工作区恢复材料。独立运行仍需本机 PyBot-TTS、pybot_singer、R5.2
的其余文件、原运行环境以及按各自许可保留的声学数据。
研究阶段只写独立文件，未把研究补丁切换为正式预设。
"""


def reconstructed(data):
    mem = BytesIO()
    with ZipFile(mem, "w", compression=ZIP_DEFLATED) as z:
        for k in sorted(data):
            z.writestr(ZipInfo(k), data[k], compress_type=ZIP_DEFLATED)
        z.writestr(ZipInfo("SHA256.txt"), manifest(data))
    check(mem, data)
    return sha256(mem.getvalue()).hexdigest()


def parent():
    data = previous.entries()
    if reconstructed(data) != PARENT or len(data) != 176:
        raise ValueError("Could not reconstruct the previous C0 research stage")
    data["snapshots/C0.sha256"] = manifest(data)
    data["前期恢复说明.txt"] = data.pop("恢复说明.txt")
    base = r52.sources()
    if reconstructed(base) != R52_SHA or len(base) != 572:
        raise ValueError("Unexpected R5.2 source snapshot")
    data["snapshots/R52.sha256"] = manifest(base)
    base["R52恢复说明.txt"] = base.pop("恢复说明.txt")
    for name, value in base.items():
        if data.setdefault(name, value) != value:
            raise ValueError("Conflicting parent sources")
    return data


def calibration():
    for key in depth.VOICES:
        for kind in depth.KINDS:
            trees.read(depth.path(key, kind), depth.VERSION)
        trees.read(support.path(key), support.VERSION)
        for j in range(2):
            trees.read(cycle_fit.path(key, j), cycle_fit.VERSION)
    for s in moments.SPEAKERS:
        moments.bank(s)
    files = [*depth.files(), *moments.files(), *support.files(), *cycle_fit.files()]
    if len(files) != 48 or len(set(files)) != len(files):
        raise ValueError("Missing aggregate models")
    for path in files:
        if not path.is_relative_to(CACHE) or path.suffix != ".npz":
            raise ValueError("Invalid model path")
        trees.checksum(path)
    return files


def entries():
    audio = verify.validate()
    data = parent()
    data["恢复说明.txt"] = NOTE.encode("utf-8-sig")
    files = [*audio, *calibration(), *HERE.glob("*.py"), HERE / "README.md"]
    files.extend(f for f in DOCS.iterdir() if f.suffix in (".md", ".csv", ".json", ".svg"))
    for path in sorted(files):
        if path.resolve() != path or not path.is_relative_to(WORKSPACE):
            raise ValueError("Source outside the workspace")
        name = path.relative_to(WORKSPACE).as_posix()
        if name in data:
            raise ValueError("Duplicate member")
        data[name] = path.read_bytes()
    if not (DOCS / "README.md").is_file():
        raise ValueError("Missing research guide")
    return data


def main(verify_only):
    data = entries()
    if not verify_only and not PATH.exists():
        build(PATH, data)
    check(PATH, data)
    sha = fingerprint(PATH)
    line = f"{sha}  {PATH.name}\n"
    file = PATH.with_suffix(".zip.sha256")
    if not verify_only and not file.exists():
        file.write_text(line, encoding="ascii", newline="\n")
    if recovery.validate(PATH) != (sha, len(data)):
        raise ValueError("Published checksum mismatch")
    print(len(data), PATH.stat().st_size, sha, PATH.name)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    main(p.parse_args().check)
