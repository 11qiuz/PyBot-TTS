"""Save the incremental W73d research and audition set. No enrollment audio or raw controls."""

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

FILE = st.DEST / "PyBotTTS-Articulation-W73d.zip"
MARK = st.DOCS / "stage-w73d.json"
FIRST = st.DEST / "00-先读我.txt"
TEXT = """PyBot-TTS   W69 至 W73d   2026-12-17

先听 123-Hand 和 122-Day，两组共约 20 秒。
123-Hand     手和边是否清楚，是否有刻意念字的感觉。
122-Day      雨停以后，天边亮起来了。听停顿和说话的自然程度。
这两组均依次为 Welt、藿藿、庄方怡。统一指定的停顿和字长相同，整句长度仍有差异。

诊断记录
119-Sky      两遍，旧 67 号台词。第二遍收到更像「天际」的反馈。
120-Flight   三遍较短的新句。分开检查声母与韵母。
121-Cards    四个字听写。保留这次失败样本以方便定位问题。
124-Cut      四遍同一句，读音和表面字调的对照。

所有音频均由文字生成。组内做响度配平，每遍间隔 0.70 秒。
renders 里有 122 至 124 的 10 条原合成 WAV 和指令回执。旧研究与新进展分期保存。
听评说明     PyBot-TTS/docs/articulation_study/listening.md
条件与次序   PyBot-TTS/docs/articulation_study/takes.csv
研究记录     PyBot-TTS/docs/articulation_study/README.md
运行说明     PyBot-TTS/tools/naturalness/articulation_study/README.md
"""
RECOVERY = (
    TEXT
    + """
本包为 W68d 后的增量研究包。原项目与前期归档继续单独保留。
前期文件  Downloads/PyBotTTS-Performance/PyBotTTS-Performance-W68d.zip
前期 SHA256  """
    + vb.PREVIOUS
    + """

使用独立保存的 SHA256 校验整个文件，再使用包内仅依赖 Python 标准库的 verify_bundle.py。
分别解压到空目录，保留前期指引。单独播放无需安装项目。
本包不含用户建档录音、原始语料、神经模型、录音相位、残差或运行缓存。
保留开发台词、授权听评、研究结果与输入散列。重做实时实验需要完整本地项目和依赖。
W71c 旧版 mobility.py 的原字节单独保存在研究目录 mobility-frozen.py.txt。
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
    for r in sorted(rows, key=lambda row: int(row["file"].split("-")[0])):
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
                    vb.SEEDS[int(r["file"].split("-")[0]) - 119],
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
    parent = WORKSPACE / "Downloads/PyBotTTS-Performance/PyBotTTS-Performance-W68d.zip"
    if vb.sha(parent) != vb.PREVIOUS:
        raise ValueError("Prior archive changed")
    write(FIRST, TEXT.encode("utf-8-sig"), checking)
    write(st.DOCS / "takes.csv", table(panels), checking)
    data = "".join(hashes[k] + "  " + k + "\n" for k in sorted(hashes))
    write(st.DOCS / "input.sha256", data.encode("utf8"), checking)
    docs = [
        p
        for p in st.DOCS.iterdir()
        if p.is_file() and p.suffix in (".json", ".md", ".csv", ".sha256", ".txt") and p != MARK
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
        name="W73d",
        date="2026-12-17",
        parent=vb.PREVIOUS,
        parent_stage=st.PIN,
        snapshot=snapshot,
        singles=singles,
        distinct_inputs=len(hashes),
        locks=locks,
        panel_frames=sum(q["frames"] for q in panels),
        historical={"mobility": recheck.BACKUP},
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
