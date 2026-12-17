"""Write only the released synthesized recordings, measurements and player to a verified ZIP."""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import zipfile
from pathlib import Path

from tools.naturalness.cyber_r3.common import read, sha

from .listening import DELIVERY
from .report import DEST
from .verify import verify

GUIDE = """PyBot R4  普通话试听包

解压整个文件夹后打开 Start.html。保持 audio 文件夹与 Start.html 同级。
无需联网，也可以用本地播放器单独打开任意 WAV。所有文件均为 24 kHz、单声道、24 位 PCM。

建议先听 examples 文件夹的《拿伞》和《雨后》。这两段由同一个朗读底座的两种声区轮流发声，每句均由文本生成。
00-Umbrella.wav       拿伞
01-Dialogue.wav       三句生活片段，对话女声
02-Narration.wav      三句叙述
03-v4-R4-F5.wav       ssb0005 同句，顺序为旧版、新版、F5
04-v4-R4-F5.wav       welt 同句，顺序相同
05-Low.wav            01 的低声区版本
06-After-Rain.wav     雨后

Start.html 包含 470 组、1,074 条完整录音。
「原生朗读」可以切换三种读法。低声区与女声使用同一套发音数据。
「F5 同句」包含 40 组三联对照，全部保留。原版 v4 是按相同种子重跑的版本。
「克隆对比」包含其余文字的四声线配对。可按人和文本集筛选。
点「隐藏版本」打乱顺序，听完点「揭晓顺序」。没有采集、上传或记录你的选择。

音频索引为 audio-index.json。evidence 目录有每句原文、识别输出、声纹、音质评分和统计结果。
原生朗读与克隆分开统计。场景演示没有计入五组汇总。自动识别错误可能包含同音字和数字写法。
R4 的克隆识别错误总体减少了，独立声纹相似度有所下降，仍存在电子感。F5 仅用作已有的参考音频。
这里不含真实人的参考原声、训练片段或模型。试听包不会安装软件，也不能单独用来合成新句子。

要试自己的文字，请在原 PyBot-TTS 工作区运行 run_r4.cmd。可选「轮流对读」，一行一句，不用写人名。
输入自己的参考声音时，点「选参考 WAV」。首次建档通常需要数十秒。
"""


def package(dest: Path = DELIVERY, scores: Path = DEST):
    verify(dest, scores)
    if not read(scores / "metrics.json")["complete"]:
        raise ValueError("Only complete reports may be packaged")
    root = dest / "Full"
    entries = read(root / "audio-index.json")
    examples = read(dest / "excerpts.json") + read(dest / "dialogues.json")
    (root / "README.txt").write_text(GUIDE, encoding="utf-8-sig")
    files = {name: root / name for name in ("Start.html", "README.txt", "audio-index.json")}
    files.update({"audio/" + r["file"]: root / "audio" / r["file"] for r in entries})
    files.update({"examples/" + r["file"]: dest / r["file"] for r in examples})
    files.update({"examples/" + name: dest / name for name in ("excerpts.json", "dialogues.json")})
    files.update({"evidence/" + name: scores / name for name in ("metrics.json", "utterances.csv")})
    # Resolve the allow-list explicitly. Never include a user-provided source recording.
    for name in files:
        if name.startswith("/") or ".." in Path(name).parts or "\\" in name:
            raise ValueError(f"Unexpected path {name}")
    expected = {name: sha(path) for name, path in files.items()}
    # The unpacked copy next to the standalone player must match the archive.
    for name, path in files.items():
        local = root / name
        if local != path:
            local.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, local)
            if sha(local) != expected[name]:
                raise ValueError(f"Inconsistent local file {name}")
    archive = dest / "PyBot-R4-Listening.zip"
    pending = archive.with_suffix(f".{os.getpid()}.tmp")
    try:
        with zipfile.ZipFile(pending, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=2) as z:
            for name in files:
                z.write(root / name, arcname=name)
        with zipfile.ZipFile(pending, "r") as z:
            if z.namelist() != list(files):
                raise ValueError("Unexpected archive members")
            for name, digest in expected.items():
                if hashlib.sha256(z.read(name)).hexdigest() != digest:
                    raise ValueError(f"Invalid packaged recording or document {name}")
        pending.replace(archive)
    finally:
        pending.unlink(missing_ok=True)
    manifest = dest / "SHA256SUMS.txt"
    published = [archive, dest / "Listening-R4.html", *(dest / r["file"] for r in examples)]
    manifest.write_text("".join(f"{sha(p)}  {p.name}\n" for p in published), encoding="ascii")
    print(len(files), "archive members verified", archive.stat().st_size, "bytes")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dest", type=Path, default=DELIVERY)
    p.add_argument("--scores", type=Path, default=DEST)
    args = p.parse_args()
    package(args.dest, args.scores)
