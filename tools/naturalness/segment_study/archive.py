"""Save the incremental W79d research and audition set. No enrollment audio or raw controls."""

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

FILE = st.DEST / "PyBotTTS-Segments-W79d.zip"
MARK = st.DOCS / "stage-w79d.json"
FIRST = st.DEST / "00-先读我.txt"
TEXT = """PyBot-TTS   W74 至 W79d   2026 年 12 月 17 日

听写时先不要查看 takes.csv、合成回执或含顺序的实验报告。
127-Ink、128-Cue   各七遍。只记录「下一个字是……」的最后一个音，声调也可以标不确定。
129-Echo、130-Echo、131-Echo   每人四句。分别为 Welt、藿藿、庄方怡，提示语相同，目标字按声线轮换。
132-Stage、133-Stage、134-Stage   同声线顺序。每人两条连续台词，听「天台」「天亮」、身份和停连。
125-Cross、126-Release   各四遍「下一个字是天」，分别听字音清楚程度和像不像 Welt。

合辑只做组内响度匹配，每遍间隔 700 ms。renders 里按文件编号和遍次保存了 127–134 的合辑前原音，共 32 条。与同名 JSON 配对。
本阶段只用纯文字与本地发声模型合成，不播放录音片段、残差或逐帧相位。默认 R5.2 保持原样。

听评说明    PyBot-TTS/docs/segment_study/listening.md
研究结论    PyBot-TTS/docs/segment_study/README.md
运行说明    PyBot-TTS/tools/naturalness/segment_study/README.md
"""
RECOVERY = (
    TEXT
    + """
这是 W73d 之后的本地增量研究包。上一阶段另存于
Downloads/PyBotTTS-Articulation/PyBotTTS-Articulation-W73d.zip
上一阶段 SHA256  """
    + vb.PREVIOUS
    + """

用独立留存的 SHA256 校验整个文件，再用包内 verify_bundle.py 做离线检查。分别解压到空目录，保留前期指引。
直接试听只需支持 24 kHz 单声道 24 位 WAV 的播放器。复算需要本地项目、前期依赖、注册语料及声线配置。
本包包含合成音频、开发台词、获准记录的反馈、实验统计和输入散列。没有建声录音、原始语料、录音相位、残差或控制缓存。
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
    answers = json.loads((st.DOCS / "transcribe-audio.json").read_text(encoding="utf8"))[
        "answers"
    ]
    data = io.StringIO(newline="")
    w = csv.writer(data, lineterminator="\n")
    w.writerow(
        (
            "file",
            "take",
            "label",
            "condition",
            "setting",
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
            seed, text, uid, setting = vb.row_detail(
                int(r["file"].split("-")[0]), r, i - 1, answers
            )
            a = d["start"]
            b = a + d["frames"]
            w.writerow(
                (
                    r["file"],
                    i,
                    d["label"],
                    r["kind"],
                    setting,
                    f"{a/24000:.6f}",
                    f"{b/24000:.6f}",
                    text,
                    uid,
                    seed,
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
    parent = WORKSPACE / "Downloads/PyBotTTS-Articulation/PyBotTTS-Articulation-W73d.zip"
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
        name="W79d",
        date="2026-12-17",
        parent=vb.PREVIOUS,
        parent_stage=st.PIN,
        snapshot=snapshot,
        singles=singles,
        distinct_inputs=len(hashes),
        locks=locks,
        panel_frames=sum(q["frames"] for q in panels),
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
