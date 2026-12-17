"""Save the incremental W61c research and audition set. No enrollment audio or raw controls."""

from __future__ import annotations
import argparse
import csv
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from ..c0_dynamics.corpus import WORKSPACE
from ..cyber_r5.bundle import build, check
from . import study as st, recheck, verify_bundle as vb

FILE = st.DEST / "PyBotTTS-Welt-W61c.zip"
MARK = st.DOCS / "stage-w61c.json"
FIRST = st.DEST / "00-先读我.txt"
TEXT = """PyBot-TTS   W53 至 W61c   2026-12-17

先听 95-Return.wav 和 96-Walk.wav。三人顺序均为 Welt、藿藿、庄方怡。
95  从低落到松一口气，重音和词长可指定。
96  前半是“你听，雨已经停了”，后半是邀约。
78  Welt 独立长句。
88  藿藿“星星”重音，旧版与高音保护。
86  只改“你听”后的一处停顿。
92  Welt 原版、放慢“再也”、放慢“见不到你了”、两处都放慢。
93  三种声线使用相同的两处词长和停顿。
97  Welt 门外有人的提醒。

全部从文字生成。23 个编号、65 遍，另有 16 条配平前的独立 WAV 和时间回执。
组间响度不保证相同。每个文件重新从第一遍编号。
试听地图  PyBot-TTS/docs/source_study/listening.md
研究说明  PyBot-TTS/docs/source_study/README.md
本地运行  PyBot-TTS/tools/naturalness/source_study/README.md
"""
RECOVERY = (
    TEXT
    + """
这是增量研究包，前期归档独立保留。
前期文件  Downloads/PyBotTTS-Welt-Harmonics/PyBotTTS-Welt-W52d.zip
前期 SHA256  """
    + vb.PREVIOUS
    + """
先检查独立的 .zip.sha256 或可信摘要，另存到空目录。用标准库校验器检查包内清单。
若需要全部历史记录，将两期分别展开到不同空目录，参照 W52d 说明恢复更早的版本。

本包不含用户建档录音、原始波形、逐帧录音相位、残差、底座或机器缓存。
文档保留开发材料的文字、用户反馈、实验数字和输入摘要。所有试听均为程序生成。
只需播放 WAV 可直接打开。重做研究需要本机完整项目、依赖、锁定记录和本地输入。
"""
)


def relative(p):
    if not p.is_file() or p.resolve() != p or not p.is_relative_to(WORKSPACE):
        raise ValueError("Unsafe input " + str(p))
    return p.relative_to(WORKSPACE).as_posix()


def write(p, data, checking):
    if checking and not p.is_file():
        raise FileNotFoundError(p)
    st.write(p, data)


def table(rows):
    data = io.StringIO(newline="")
    w = csv.writer(data, lineterminator="\n")
    w.writerow(
        (
            "file",
            "take",
            "label",
            "condition",
            "start_s",
            "end_s",
            "text",
            "uid",
            "seed",
            "start_sample",
            "samples",
            "input_sha256",
            "output_sha256",
            "file_sha256",
        )
    )
    for r in sorted(rows, key=lambda row: row["file"]):
        for i, d in enumerate(r["takes"], 1):
            a = d["start"]
            b = a + d["frames"]
            w.writerow(
                (
                    r["file"],
                    i,
                    d["label"],
                    r["kind"],
                    f"{a/24000:.6f}",
                    f"{b/24000:.6f}",
                    r["text"],
                    r["uid"],
                    r["seed"],
                    a,
                    d["frames"],
                    d["input_sha256"],
                    d["output_sha256"],
                    r["sha256"],
                )
            )
    return data.getvalue().encode("utf-8-sig")


def entries(checking):
    locks, hashes = recheck.index()
    panels, singles = recheck.listening()
    parent = st.hs.DEST / "PyBotTTS-Welt-W52d.zip"
    if vb.sha(parent) != vb.PREVIOUS:
        raise ValueError("Prior archive changed")
    write(FIRST, TEXT.encode("utf-8-sig"), checking)
    write(st.DOCS / "takes.csv", table(panels), checking)
    data = "".join(hashes[k] + "  " + k + "\n" for k in sorted(hashes))
    write(st.DOCS / "input.sha256", data.encode("utf8"), checking)
    docs = [
        p
        for p in st.DOCS.iterdir()
        if p.is_file() and p.suffix in (".json", ".md", ".csv", ".sha256") and p != MARK
    ]
    src = [p for p in st.HERE.iterdir() if p.is_file() and p.suffix in (".py", ".md")]
    audio = [st.DEST / q["file"] for q in panels] + [
        st.DEST / "renders" / (name + suffix) for name in singles for suffix in (".json", ".wav")
    ]
    files = [*docs, *src, *audio, FIRST]
    snapshot = {relative(p): vb.sha(p) for p in files}
    if len(snapshot) != len(files):
        raise ValueError("Duplicate inputs")
    meta = dict(
        name="W61c",
        date="2026-12-17",
        parent=vb.PREVIOUS,
        parent_stage=st.PIN,
        snapshot=snapshot,
        singles=singles,
        distinct_inputs=len(hashes),
        locks=locks,
        panel_frames=sum(q["frames"] for q in panels),
        superseded={"rain": "rain_check"},
    )
    write(
        MARK,
        (
            json.dumps(meta, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n"
        ).encode("utf8"),
        checking,
    )
    return {
        "恢复说明.txt": RECOVERY.encode("utf-8-sig"),
        **{relative(p): p.read_bytes() for p in [*files, MARK]},
    }


def run(checking=False):
    data = entries(checking)
    if not checking and not FILE.exists():
        with TemporaryDirectory(dir=st.DEST) as temp:
            dest = Path(temp) / FILE.name
            build(dest, data)
            vb.verify(dest, vb.sha(dest))
            if FILE.exists():
                raise FileExistsError(FILE)
            dest.rename(FILE)
    check(FILE, data)
    h = vb.sha(FILE)
    write(FILE.with_suffix(".zip.sha256"), f"{h}  {FILE.name}\n".encode("ascii"), checking)
    print(json.dumps(vb.verify(FILE), indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    run(p.parse_args().check)
