"""Save the incremental W68d research and audition set. No enrollment audio or raw controls."""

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

FILE = st.DEST / "PyBotTTS-Performance-W68d.zip"
MARK = st.DOCS / "stage-w68d.json"
FIRST = st.DEST / "00-先读我.txt"
TEXT = """PyBot-TTS   W62 至 W68d   2026-12-17

先听三条独立台词。每条从头编号。
113-Return.wav     藿藿重逢，抽气后努力说完一句话。
114-Relief.wav     庄方怡听到可以出院的消息。
115-StepBack.wav   Welt 现场示警。

如果只想核对一个问题，可以直接听下面的对应组。
117 和 118     听「手」「边」的字调。102 和 103 只比较改调。
109            同一重逢场景，两种发声。没有额外插入抽气。
110            庄方怡劝阻。压着怒气和放声警告。
116            庄方怡在雨后追问。两遍台词相同，区别在中间的抽泣声。
104 到 106     三人分别在同一个情境下说话。顺序为 Welt、藿藿、庄方怡。

全部由文字生成。21 个编号、54 遍，另有 30 条独立 WAV 和对应的 JSON 回执。
同一组各遍的活动声级配平，遍间相隔 0.70 秒。组间响度不同。
台词和听评说明  PyBot-TTS/docs/phrase_study/listening.md
研究与实验结论  PyBot-TTS/docs/phrase_study/README.md
运行和控制方式  PyBot-TTS/tools/naturalness/phrase_study/README.md
"""
RECOVERY = (
    TEXT
    + """
本包为 W61c 后的增量研究包。前期归档继续单独保留。
前期文件  Downloads/PyBotTTS-Welt-Source/PyBotTTS-Welt-W61c.zip
前期 SHA256  """
    + vb.PREVIOUS
    + """

先用可信摘要或独立保存的 .zip.sha256 核对归档。包内有只依赖 Python 标准库的校验器。
恢复时分别解压到空目录，保留上期指引和原有项目内容。单独播放 WAV 无需安装项目。
不含用户的建档录音、任何原始发声片段、神经模型、残差信号、逐帧录音相位或机器缓存。
保留了开发台词、用户授权反馈、输入散列和研究结果。重建实验仍需完整本地项目和依赖。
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
                    st.SEED,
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
    parent = st.ss.DEST / "PyBotTTS-Welt-W61c.zip"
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
        name="W68d",
        date="2026-12-17",
        parent=vb.PREVIOUS,
        parent_stage=st.PIN,
        snapshot=snapshot,
        singles=singles,
        distinct_inputs=len(hashes),
        locks=locks,
        panel_frames=sum(q["frames"] for q in panels),
        superseded=recheck.PRIOR,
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
