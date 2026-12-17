"""Build or compare the local research snapshot; never include TRAIN audio or per-frame inputs."""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np

from tools.naturalness.cyber_r5.bundle import build, check
from . import ap_features, coordinates, coincidence, lag_filter, moment_fit, sweep
from .corpus import CACHE, DOCS, WORKSPACE, fingerprint
from .listen import DEST
from .verify import validate

ARCHIVE = DEST / "PyBotTTS-C0-Research.zip"
NOTE = """PyBot-TTS 纯参数研究，2026-12-15 晚间保存。

请解压至独立目录，按 SHA256.txt 校验。先读 PyBot-TTS/docs/c0_dynamics/README.md。
Downloads/PyBotTTS-C0-Dynamics 里的 12 个 WAV 均为新生成的诊断声音。
01 至 05 和 11 至 12 为同次发音重合成，06 至 10 为文字合成。
.cache/c0_dynamics 中只含数值树、回归充分统计量和协方差等汇总。
不含真人波形、逐帧参数库、原始相位、残差、神经模型、第三方语料或 Git 目录。
独立重算仍需本地 PyBot-TTS、pybot_singer、R5.2 环境与原有使用权限内的数据。
R5.2 阶段恢复包单独保存。请勿直接覆盖之后的工作区。
"""


def numeric():
    files = [coordinates.STORE, lag_filter.PATH, ap_features.GRAM, sweep.GRAM]
    files.extend(coincidence.ROOT / (s + ".npz") for s in coincidence.VOICES)
    files.extend(
        CACHE / ("expectation-" + moment_fit.HASH[:14] + f"-{dim}.npz") for dim in moment_fit.DIMS
    )
    allowed = {
        "cov",
        "gram",
        "xy",
        "dims",
        "columns",
        "dim",
        "version",
        "build",
        "feat",
        "threshold",
        "value",
        "left",
        "right",
    }
    for f in files:
        if not f.resolve().is_relative_to(CACHE):
            raise ValueError("Unexpected numeric path")
        with np.load(f, allow_pickle=False) as z:
            if not set(z.files) <= allowed:
                raise ValueError(f"Unexpected numeric data in {f}")
            for k in z.files:
                a = z[k]
                if a.dtype.kind in "fiu" and not np.isfinite(a).all():
                    raise ValueError("Invalid calibration")
                if a.dtype.kind not in "fiu" and not (a.ndim == 0 and a.dtype.kind == "U"):
                    raise ValueError("Only numeric or scalar metadata")
        yield f


def entries():
    names = validate()
    here = Path(__file__).resolve().parent
    files = set(here.glob("*.py"))
    files.add(here / "README.md")
    files.update(f for f in DOCS.iterdir() if f.suffix in {".md", ".csv", ".json"})
    files.update(DEST / f for f in (*names, "manifest.json", "pulse.json"))
    files.update(numeric())
    if not (DOCS / "README.md").is_file():
        raise ValueError("Research index missing")
    out = {"恢复说明.txt": NOTE.encode("utf-8-sig")}
    for f in sorted(files):
        if f.resolve() != f or not f.is_relative_to(WORKSPACE):
            raise ValueError("Unexpected research input")
        out[f.relative_to(WORKSPACE).as_posix()] = f.read_bytes()
    return out


def main(verify):
    data = entries()
    if not verify and not ARCHIVE.exists():
        build(ARCHIVE, data)
    check(ARCHIVE, data)
    sha = fingerprint(ARCHIVE)
    line = f"{sha}  {ARCHIVE.name}\n"
    out = ARCHIVE.with_suffix(".zip.sha256")
    if not verify and not out.exists():
        out.write_text(line, encoding="ascii", newline="\n")
    if out.read_text(encoding="ascii") != line:
        raise ValueError("Incorrect published checksum")
    print(len(data), ARCHIVE.stat().st_size, sha, ARCHIVE.name)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    main(p.parse_args().check)
