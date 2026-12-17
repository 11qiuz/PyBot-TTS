"""Save or verify the W52d checkpoint, without changing historical studies or exporting training recordings."""

from __future__ import annotations
import argparse
import csv
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from ..c0_dynamics.corpus import digest, read, WORKSPACE
from ..cyber_r5.bundle import build, check
from ..register_study import playlist
from . import study as st, recheck, verify_bundle as vb

FILE = st.DEST / "PyBotTTS-Welt-W52d.zip"
FIRST = st.DEST / "00-先读我.txt"
LAST = st.DOCS / "stage-w52d.json"
TEXT = """PyBot-TTS   Welt   W42b 到 W52d     2026-12-17

优先试听纯文字
74-Answer.wav    “不可能”前后是否像同一人。W28、只改动态音色、再做整段校正。
67-Sky.wav       “越过”和“天际”。W28、新读法、新读法局部放慢。
69-Remember.wav  新句“你还记得吗”。W28、舒展、再慢些。
renders/moving-45b2a2884ab7.wav    只有一遍的新句“你听，雨已经停了”。

同句诊断
72-Calibrate.wav  同句 C0、只校正低段、校正全部频带。均借助原发音的数值控制。
70、71 比较两种时钟下改变音色的作用。70 全部、71 后三遍依赖同句分析。
56、57、60、61、62 也只有首遍为纯文字。
每个文件内部从头编号。53 段纯文字、26 段同句诊断，外加一条独立新句。

研究总览  PyBot-TTS/docs/harmonic_study/README.md
试听索引  PyBot-TTS/docs/harmonic_study/listening.md
起止时间  PyBot-TTS/docs/harmonic_study/takes.csv
复现工具  PyBot-TTS/tools/naturalness/harmonic_study/README.md
"""
RECOVERY = (
    TEXT
    + """
先校验 ZIP，再在空目录展开。SHA256.txt 覆盖本包中除它自身之外的文件。
在 Downloads/PyBotTTS-Welt 里保留旧 W42a 的完整 ZIP 和原摘要。
W42a 中又保留两个更早的 ZIP。完整阅读跨期目录时在另一个空目录逐级核验和展开。
合并的顺序为 P6、S1、W42a、W52d，保留原来的目录关系和旧压缩包。

研究副本不含源录音、生成所需的完整工程或底座，也不含本次本机缓存。
local-cache.sha256 只列出核对本机实验缓存所需的摘要。不可把它当成还原训练数据。
试听可以直接播放。所有试听声音均由数值控制重新发声。
"""
)


def sha(p):
    with p.open("rb") as f:
        return vb.digest(f)


def relative(p):
    if not p.is_file() or p.resolve() != p or not p.is_relative_to(WORKSPACE):
        raise ValueError("Unsafe input " + str(p))
    return p.relative_to(WORKSPACE).as_posix()


def write(p, body, checking):
    if checking and not p.is_file():
        raise FileNotFoundError(p)
    st.write(p, body)


def list_audio(checking):
    rows = sorted(
        (row for k in st.DOCS.glob("*-audio.json") for row in read(k)), key=lambda q: q["file"]
    )
    if [int(d["file"][:2]) for d in rows] != list(range(52, 75)):
        raise ValueError("Missing panel")
    paths = []
    takes = dict(text=0, same_utterance=0)
    out = io.StringIO(newline="")
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(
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
    for item in rows:
        path = playlist.check(st.DEST, item)
        paths.append(path)
        number = int(item["file"][:2])
        for j, d in enumerate(item["takes"], 1):
            flag = number in (70, 72) or (number in (56, 57, 60, 61, 62, 71) and j != 1)
            if d.get("uses_reference", False) != flag or (item["kind"] == "text" and flag):
                raise ValueError("Incorrect diagnostic label")
            kind = "same_utterance" if flag else "text"
            takes[kind] += 1
            lo = d["start"]
            hi = lo + d["frames"]
            writer.writerow(
                (
                    path.name,
                    j,
                    d["label"],
                    kind,
                    f"{lo/24000:.6f}",
                    f"{hi/24000:.6f}",
                    item["text"],
                    item["uid"],
                    item["seed"],
                    lo,
                    d["frames"],
                    d["input_sha256"],
                    d["output_sha256"],
                    item["sha256"],
                )
            )
    write(st.DOCS / "takes.csv", out.getvalue().encode("utf-8-sig"), checking)
    one = read(st.DOCS / "rain.json")
    single = st.DEST / one["file"]
    if sha(single) != one["sha256"]:
        raise ValueError("Independent speech changed")
    return [*paths, single], dict(
        panels=len(paths), takes=takes, frames=sum(q["frames"] for q in rows), single=one["file"]
    )


def studies(checking):
    hashes = {}
    locks = {}
    for name in recheck.ORDER:
        d = read(st.DOCS / (name + "-lock.json"))
        lock = d["sha256"]
        if lock != digest(json.dumps(d["inputs"], sort_keys=True)):
            raise ValueError("Bad inputs " + name)
        locks[name] = lock
        for k, h in d["inputs"].items():
            if k in hashes and hashes[k] != h:
                raise ValueError("Conflicting input " + k)
            hashes[k] = h
    for k, h in hashes.items():
        p = WORKSPACE / k
        if relative(p) != k or sha(p) != h:
            raise ValueError("Study input drift " + k)
    local = {k: h for k, h in hashes.items() if k.startswith(".cache/")}
    for name in recheck.ORDER:
        if name == "diction":
            if any((st.DOCS / (name + s)).exists() for s in (".json", ".csv")):
                raise ValueError("Incomplete experiment promoted")
            for file in (st.CACHE / name).glob("*.json"):
                if read(file)["version"] != locks[name]:
                    raise ValueError("Unexpected prior fragment")
                local[relative(file)] = sha(file)
            continue
        result = read(st.DOCS / (name + ".json"))
        if result["version"] != locks[name]:
            raise ValueError("Version mismatch " + name)
        if "table" in result and sha(st.DOCS / (name + ".csv")) != result["table"]:
            raise ValueError("Table mismatch " + name)
        for case, h in result.get("cases", {}).items():
            file = st.CACHE / name / (case + ".json")
            if sha(file) != h:
                raise ValueError("Case mismatch")
            local[relative(file)] = h
        if name in ("supervision", "flow_data", "action_data"):
            d = result["rows" if name == "flow_data" else "files"]
            for case, z in d.items():
                file = st.CACHE / name / (case + ".npz")
                if sha(file) != z["sha256"]:
                    raise ValueError("Training input changed")
                local[relative(file)] = z["sha256"]
    lines = "".join(f"{local[k]}  {k}\n" for k in sorted(local))
    write(st.DOCS / "local-cache.sha256", lines.encode("utf8"), checking)
    return locks, len(local), len(hashes)


def entries(checking):
    parent = WORKSPACE / vb.PARENT
    if sha(parent) != vb.PREVIOUS:
        raise ValueError("Prior archive changed")
    locks, count, total = studies(checking)
    sounds, audio = list_audio(checking)
    write(FIRST, TEXT.encode("utf-8-sig"), checking)
    scripts = [*st.HERE.glob("*.py"), st.HERE / "README.md"]
    docs = [
        k
        for k in st.DOCS.iterdir()
        if k.is_file() and k.suffix in (".json", ".csv", ".npz", ".md", ".sha256") and k != LAST
    ]
    paths = [*docs, *scripts, FIRST, *sounds]
    snapshot = {relative(k): sha(k) for k in sorted(paths)}
    state = dict(
        name="W52d",
        date="2026-12-17",
        parent=vb.PREVIOUS,
        locks=locks,
        distinct_inputs=total,
        incomplete=["diction"],
        cache_files=count,
        audio=audio,
        snapshot=snapshot,
    )
    write(
        LAST,
        (
            json.dumps(state, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
            + "\n"
        ).encode("utf8"),
        checking,
    )
    result = {"恢复说明.txt": RECOVERY.encode("utf-8-sig")}
    for p in [*paths, LAST, parent, parent.with_suffix(".zip.sha256")]:
        k = relative(p)
        if k in result:
            raise ValueError("Duplicate input")
        result[k] = p.read_bytes()
    return result


def run(checking=False):
    inputs = entries(checking)
    if not checking and not FILE.exists():
        with TemporaryDirectory(dir=st.DEST) as d:
            p = Path(d) / FILE.name
            build(p, inputs)
            vb.verify(p, sha(p))
            if FILE.exists():
                raise FileExistsError(FILE)
            p.rename(FILE)
    check(FILE, inputs)
    h = sha(FILE)
    write(FILE.with_suffix(".zip.sha256"), f"{h}  {FILE.name}\n".encode("ascii"), checking)
    print(json.dumps(vb.verify(FILE), indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    run(p.parse_args().check)
