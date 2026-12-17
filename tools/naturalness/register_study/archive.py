"""Deterministic W42a checkpoint with independently sealed P6 and S1 ancestors."""

from __future__ import annotations
import argparse
import json
from pathlib import Path
from hashlib import sha256
import re
from ..cyber_r5.bundle import build, check
from ..c0_dynamics.corpus import WORKSPACE
from . import checkpoint as cp, corpus, verify_bundle as vb

FILE = corpus.DEST / "PyBotTTS-Welt-W42a.zip"
FIRST = corpus.DEST / "00-先读我.txt"
INTRO = """PyBot-TTS   Welt   W42a 阶段保存   2026-12-16

试听均为程序合成。打开同目录下的 WAV 即可。
建议先听 49-Tian、51-Motion，然后选 39-Return 或 40-Time 核对纯文字效果。
49 追查“天”是否清楚，依次为故意缩短、原版、只延长、延长并加强。
50 依次为原版、只加强、温和版。
51 沿用 20 的首尾两遍，第二遍从同一句分析谱形推算力度。
20、51 每遍都有同句分析谱形，不能用作纯文字成绩。
39–42 为未建档文字，依次为 R5.2、W28、W29。
43 和 44 是同一句的文字版与 C0 分析重合成，先听各文件第一遍。
两轮反馈及全部 51 个文件的说明见工作区下列资料。

研究总览    PyBot-TTS/docs/register_study/README.md
试听索引    PyBot-TTS/docs/register_study/listening.md
片段时间    PyBot-TTS/docs/register_study/takes.csv
复现说明    PyBot-TTS/tools/naturalness/register_study/README.md
"""
RECOVER = (
    INTRO
    + """
本期压缩包保留工作区相对路径。请先校验，在独立目录恢复，保留现有工作区。
根目录 SHA256.txt 覆盖除它自身以外的每一项。外部 ZIP 同名 .sha256 校验整包。
本期含新增源代码、试验锁、结果表、研究说明、合成试听和数值拟合文件。
其中 .cache/register_study/level_fit 只有 9 个数值树文件，解压时请保留隐藏路径。
本机的逐帧缓存不随恢复包分发，可用 local-cache.sha256 检查原工作区。

Downloads 下另保存两期已核对的完整旧包，保持原始 ZIP 及其摘要。
先把 PyBotTTS-C0-Prediction 中的 ZIP 解到另一个空目录并核验。
它保留了 R5.2 和早期 C0 资料。再独立核验 PyBotTTS-C0-Solver 中的 ZIP。
依 P6、S1、本期的顺序，在空白副本中按相对路径合并。原旧包也保留原路径。
代码与研究校验依赖本机其他工程、依赖库、数值底座和许可范围内的数据。
不含原始录音库、原始逐帧相位、波形残差、神经权重或版本库。
验证包完整性只需标准库。核对研究输入则需要上述本机材料及缓存。
"""
)


def docs_check():
    for p in [*corpus.HERE.glob("*.md"), *corpus.DOCS.glob("*.md")]:
        for x in re.findall(r"\]\(([^()]*)\)", p.read_text(encoding="utf8")):
            s = x.split("#")[0]
            if s and not s.startswith(("http://", "https://")) and not (p.parent / s).is_file():
                raise ValueError(f"Broken link in {p.name} to {s}")


def entries():
    docs_check()
    docs = corpus.DOCS
    here = corpus.HERE
    for p in (
        docs / "README.md",
        here / "README.md",
        docs / "listening.md",
        docs / "ridges.md",
        docs / "tian.md",
        docs / "seams.md",
        docs / "paths.md",
        FIRST,
    ):
        if not p.is_file():
            raise ValueError("Missing item " + p.name)
    if cp.hash_file(cp.STATE) != vb.STAGE_SHA:
        raise ValueError("Wrong stage")
    if FIRST.read_text(encoding="utf-8-sig") != INTRO:
        raise ValueError("Different listening guide")
    files = set(here.glob("*.py")) | {here / "README.md", FIRST}
    for p in docs.iterdir():
        if not p.is_file() or p.suffix not in (".md", ".json", ".csv", ".npz", ".svg", ".sha256"):
            raise ValueError("Review unexpected file " + str(p))
        files.add(p)
    files.update(cp.models())
    files.update(corpus.DEST / t["file"] for _, t in cp.listing())
    for name, (h, n) in vb.PARENTS.items():
        p = WORKSPACE / name
        if cp.hash_file(p) != h:
            raise ValueError("Unexpected prior archive " + name)
        files.update((p, p.with_suffix(".zip.sha256")))
    data = {"恢复说明.txt": RECOVER.encode("utf-8-sig")}
    for p in sorted(files):
        if p.resolve() != p or not p.is_relative_to(WORKSPACE) or not p.is_file():
            raise ValueError("Invalid source")
        key = p.relative_to(WORKSPACE).as_posix()
        if key in data:
            raise ValueError("Duplicate entry")
        data[key] = p.read_bytes()
    return data


def write_once(p, body, checking):
    if not checking and not p.exists():
        with p.open("xb") as out:
            out.write(body)
    if p.read_bytes() != body:
        raise ValueError("Digest or guide mismatch")


def run(checking):
    cp.run()
    write_once(FIRST, INTRO.encode("utf-8-sig"), checking)
    data = entries()
    if not checking and not FILE.exists():
        from tempfile import TemporaryDirectory

        with TemporaryDirectory(dir=FILE.parent) as folder:
            temp = Path(folder) / FILE.name
            build(temp, data)
            h = cp.hash_file(temp)
            result = vb.verify(temp, h)
            if result["files"] != len(data):
                raise ValueError("Incomplete build")
            if FILE.exists():
                raise FileExistsError(FILE)
            temp.rename(FILE)
    check(FILE, data)
    h = cp.hash_file(FILE)
    write_once(FILE.with_suffix(".zip.sha256"), f"{h}  {FILE.name}\n".encode("ascii"), checking)
    answer = vb.verify(FILE)
    if answer["files"] != len(data) or answer["sha256"] != sha256(FILE.read_bytes()).hexdigest():
        raise ValueError("Not verified")
    print(json.dumps(answer, indent=2))
    print(FILE)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    run(p.parse_args().check)
