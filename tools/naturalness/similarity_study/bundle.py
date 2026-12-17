"""Immutable, portable, local-only W80–W85b and SV1–SV9 research bundle."""

from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

from . import study as st, audit, verify_bundle as vb

DEST = st.OUT / "PyBotTTS-W85b-SV9.zip"
DIGEST = DEST.with_suffix(".zip.sha256")
ROOT_NOTE = (
    """PyBot-TTS    W80–W85b  /  SV1–SV9    2026-12-17

从 Downloads/PyBotTTS-Similarity/评测报告.md 开始。
声线与情绪表演    Downloads/PyBotTTS-Similarity/Blind/试听说明.md
首字辨调          Downloads/PyBotTTS-Coda/Blind/试听说明.md
如果先听，请暂不查看含有答案、版本顺序和台词的清单、单句目录与代码。
人耳答案另行记录。盲序不会因为单条自动得分改变。

研究与复现
PyBot-TTS/docs/similarity_study/README.md
PyBot-TTS/docs/coda_study/README.md
PyBot-TTS/tools/naturalness/similarity_study/README.md
PyBot-TTS/tools/naturalness/coda_study/README.md

先核对外部保存的 ZIP SHA-256，再将本地增量包解压到新目录。用 Python 3.11 或更新版本运行
python -B verify_bundle.py
也可在原包外用受信任的校验程序直接检查 ZIP，不必解压音频。
这是 W79d 之后的增量包。之前的工程、环境和素材另存，部分历史链接需在原工作区打开。
前一包 PyBotTTS-Segments-W79d.zip 的 SHA-256
"""
    + vb.PARENT
    + """

保留 74 个合成 WAV、开发台词、授权反馈、统计、代码、锁和输入指纹。试听中包含已有 F5 合成对照。
没有模型权重、原始建声录音、下载的语音和网页、原始发声参数缓存、声纹向量、残差或逐帧相位。
这份增量包保留本地开发记录与盲听答案，请勿当作可外发语料。
"""
)


def allowed(root, extensions):
    for p in root.rglob("*"):
        if p.is_file() and p.suffix in extensions and "__pycache__" not in p.parts:
            if p.resolve() != p or not p.is_relative_to(st.WORK):
                raise ValueError("Unsafe file")
            yield p


def files(kind):
    folder = st.REPO / "docs" / (kind + "_study")
    code = st.HERE.parent / (kind + "_study")
    out = audit.Y if kind == "coda" else st.OUT
    mark = st.WORK / (vb.CODA if kind == "coda" else vb.SIM)
    items = [p for p in allowed(folder, {".md", ".json", ".csv", ".txt"}) if p != mark]
    items += list(allowed(code, {".md", ".py"}))
    items += list(allowed(out / "Blind", {".md", ".wav"}))
    if kind == "coda":
        items += list(allowed(out / "factor", {".wav"}))
        items += list(allowed(out / "renders", {".wav", ".json"}))
    else:
        items += [out / "评测报告.md", out / "声线评测.html"]
    for p in items:
        vb.checkname(st.rel(p))
    if len(set(items)) != len(items) or len([p for p in items if p.suffix == ".wav"]) != (
        61 if kind == "coda" else 13
    ):
        raise ValueError("Unexpected bundle material")
    return sorted(items)


def member_list(check):
    report = st.read(st.DOCS / "results/audit.json")
    if (
        report["prior"] != vb.PARENT
        or st.sha(st.STAGE) != st.PIN
        or report["code"] != st.sha(st.HERE / "audit.py")
    ):
        raise ValueError("Stale audit")
    if st.sha(st.OUT.parent / "PyBotTTS-Segments/PyBotTTS-Segments-W79d.zip") != vb.PARENT:
        raise ValueError("Prior package")
    items = {}
    for kind, code, mark in (("coda", "W85b", vb.CODA), ("similarity", "SV9", vb.SIM)):
        group = files(kind)
        d = dict(
            name=code,
            date="2026-12-17",
            parent=vb.PARENT,
            parent_stage=st.PIN,
            snapshot={st.rel(p): st.sha(p) for p in group},
        )
        if kind == "similarity":
            d.update(coda=st.sha(st.WORK / vb.CODA), audit=st.sha(st.DOCS / "results/audit.json"))
        if check and not (st.WORK / mark).exists():
            raise FileNotFoundError(mark)
        st.save(st.WORK / mark, d)
        items.update({st.rel(p): p for p in group})
        items[mark] = st.WORK / mark
    items[vb.NOTE] = ROOT_NOTE.encode("utf-8-sig")
    items[vb.PORTABLE] = st.HERE / "verify_bundle.py"

    def checksum(v):
        import hashlib

        return vb.sha(v) if isinstance(v, Path) else hashlib.sha256(v).hexdigest()

    items[vb.LIST] = "".join(checksum(items[k]) + "  " + k + "\n" for k in sorted(items)).encode()
    return items


def pack(path, items):
    with ZipFile(path, "x", compression=ZIP_DEFLATED, compresslevel=6) as z:
        for k, v in sorted(items.items()):
            vb.checkname(k)
            info = ZipInfo(k, date_time=(2026, 12, 17, 0, 0, 0))
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            info.compress_type = ZIP_DEFLATED
            z.writestr(info, v.read_bytes() if isinstance(v, Path) else v, compresslevel=6)
    return vb.archive(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=("build", "verify"))
    a = p.parse_args()
    checking = a.task == "verify"
    if checking and (not DEST.is_file() or not DIGEST.is_file()):
        raise FileNotFoundError(DEST)
    items = member_list(checking)
    with TemporaryDirectory(dir=st.OUT) as d:
        path = Path(d) / "bundle.zip"
        stats = pack(path, items)
        h = vb.sha(path)
        expected = (h + "  " + DEST.name + "\n").encode("ascii")
        if checking:
            if (
                DEST.resolve() != DEST
                or DIGEST.resolve() != DIGEST
                or DIGEST.read_bytes() != expected
            ):
                raise ValueError("Unexpected digest file")
        else:
            st.store(DEST, path.read_bytes())
            st.store(DIGEST, expected)
        if vb.archive(DEST, h) != stats:
            raise ValueError("Recreated bundle changed")
        print(stats, DEST.stat().st_size, h)


if __name__ == "__main__":
    main()
