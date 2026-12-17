"""One complete offline reading set, preserving the 383 original SV9 files."""

from pathlib import Path
from tempfile import TemporaryDirectory
import argparse
import re
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from ..similarity_study import study as st, verify_bundle as prev
from . import base as b, verify_timing as v
from .base import check

ZIP = b.OUT / "PyBotTTS-W85b-SV10.zip"
DIGEST = ZIP.with_suffix(".zip.sha256")
NOTE = (
    """PyBot-TTS   W85b   SV1–SV10    2026-12-17

建议先打开 Downloads/PyBotTTS-Similarity/声线评测.html。
完整的首轮报告和 135–151 号试听沿用已封存的 SV9。
SV10 追加的两组可选听辨在 Downloads/PyBotTTS-Timing/Blind/试听说明.md。
要保留第一次听感，先别看解答或实验条件。

SV10 机制复核    PyBot-TTS/docs/timing_study/README.md
成品距离配平      PyBot-TTS/docs/timing_study/physical.md
上一轮综合报告    PyBot-TTS/docs/similarity_study/README.md
字音与时长研究    PyBot-TTS/docs/coda_study/README.md

这是本地增量研究记录，不含建声原声、真人留样、下载录音、模型、声纹向量或合成缓存。
包含 76 份合成 WAV，部分是含早前 F5 成品的试听对照。
阅读与播放无需模型。重新计算依赖原工程及缓存。部分历史链接只在原工作区有效。
开发记录中有已获准转交的反馈、盲听答案以及本机路径，勿当作可外发语料。

请用另存的 SHA-256 检查压缩包。解压至新目录后，在根目录执行 python -I -B verify_timing.py。
members-sv10.sha256 覆盖整个增量包中除自身外的文件。旧 members.sha256、
verify_bundle.py 和 00-先读我.txt 仅覆盖上一步 383 个文件。旧核验器不会接受新版 ZIP。
本包保留前一包所有文件的原路径与字节。其独立 ZIP 的 SHA-256 为
"""
    + b.ARCHIVE_DIGEST
    + "\n"
)


def group():
    files = []
    for folder, exts in (
        (b.DOC, {".md", ".json", ".csv", ".txt"}),
        (b.HERE, {".md", ".py"}),
        (b.OUT / "Blind", {".wav", ".md"}),
    ):
        for p in folder.rglob("*"):
            if not p.is_file() or "__pycache__" in p.parts or p == st.WORK / v.STAGE:
                continue
            check(p.resolve() == p and p.is_relative_to(folder) and p.suffix in exts, p)
            files.append(p)
    return sorted(files)


def assemble():
    prev.archive(b.PREV_ARCHIVE, b.ARCHIVE_DIGEST)
    with ZipFile(b.PREV_ARCHIVE) as src:
        items = {k: src.read(k) for k in src.namelist()}
    old_count = len(items)
    snapshot = {}
    referenced = 0
    for path in group():
        key = v.safe(st.rel(path))
        check(key not in items, "Repeated item")
        items[key] = path.read_bytes()
        snapshot[key] = v.sha(items[key])
        if path.suffix == ".md":
            for href in re.findall(r"\]\(([^)]+)\)", items[key].decode("utf-8-sig")):
                if href.startswith(("https:", "http:", "#")):
                    continue
                target = (path.parent / href.split("#")[0]).resolve()
                check(target.is_relative_to(st.WORK) and target.exists(), f"{key} {href}")
                referenced += 1
    for k in (
        v.ROOT + "README.md",
        v.MODULES + "README.md",
        v.ROOT + "audit.json",
        v.ROOT + "physical.md",
        v.ROOT + "physical-audit.json",
        v.ROOT + "results/summary.json",
        v.ROOT + "results/waveform.json",
    ):
        check(k in snapshot, k)
    report = st.read(b.DOC / "audit.json")
    for part, path in (
        ("code", v.MODULES + "audit.py"),
        ("summary", v.ROOT + "results/summary.json"),
        ("signal", v.ROOT + "results/waveform.json"),
    ):
        check(snapshot[path] == report[part], "Stale audit")
    mark = dict(
        name="SV10",
        date="2026-12-17",
        parent=b.ARCHIVE_DIGEST,
        prior=b.PIN,
        retained=old_count,
        audit=snapshot[v.ROOT + "audit.json"],
        supplement=snapshot[v.ROOT + "physical-audit.json"],
        snapshot=snapshot,
        local_links=referenced,
    )
    import json

    items[v.STAGE] = (
        json.dumps(mark, ensure_ascii=False, sort_keys=True, indent=1, allow_nan=False) + "\n"
    ).encode()
    items[v.PORTABLE] = items[v.MODULES + "verify_timing.py"]
    items[v.NOTE] = NOTE.encode("utf-8-sig")
    items[v.INVENTORY] = "".join(
        v.sha(items[k]) + "  " + k + "\n" for k in sorted(items)
    ).encode()
    v.verify(items.__getitem__, list(items))
    return items


def package(path, items):
    with ZipFile(path, "x", compression=ZIP_DEFLATED, compresslevel=6) as z:
        for k, raw in sorted(items.items()):
            info = ZipInfo(v.safe(k), date_time=(2026, 12, 17, 0, 0, 0))
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            info.compress_type = ZIP_DEFLATED
            z.writestr(info, raw, compresslevel=6)
    return v.archive(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=("check", "build", "verify"))
    task = p.parse_args().task
    items = assemble()
    with TemporaryDirectory(dir=b.CACHE) as d:
        path = Path(d) / "trial.zip"
        stats = package(path, items)
        code = v.digest(path)
        line = (code + "  " + ZIP.name + "\n").encode("ascii")
        stage = st.WORK / v.STAGE
        if task == "build":
            st.store(stage, items[v.STAGE])
            st.store(ZIP, path.read_bytes())
            st.store(DIGEST, line)
        if task != "check":
            check(
                ZIP.resolve() == ZIP
                and DIGEST.resolve() == DIGEST
                and stage.resolve() == stage
                and stage.read_bytes() == items[v.STAGE]
                and DIGEST.read_bytes() == line
                and v.archive(ZIP, code) == stats,
                "Release drift",
            )
        print("Snapshot", stats, path.stat().st_size, code, flush=True)


if __name__ == "__main__":
    main()
