"""Transactional, single-speaker local registration. No source files are retained."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from speech.catalog import PROFILES, KEY, checked, profile_meta

MAX_FILE = 12 << 20
WORKER = Path(__file__).resolve().parent / "worker.py"


def analyze(label, clips, progress=None):
    import soundfile as sf

    if not isinstance(label, str) or not label.strip() or not label.isprintable() or len(label) > 40:
        raise ValueError("请填写 1 到 40 个字符的声线名称。")
    if len(clips) != 5:
        raise ValueError("请准备同一人的五段 WAV 及对应文稿。")
    PROFILES.mkdir(exist_ok=True)
    if PROFILES.resolve() != PROFILES:
        raise ValueError("请使用包内的 profiles 目录。")
    with tempfile.TemporaryDirectory(dir=PROFILES, prefix="draft-") as scratch:
        work = Path(scratch)
        rows, seen = [], set()
        for i, (raw, text) in enumerate(clips, 1):
            if (not isinstance(text, str) or not 1 <= len(text.strip()) <= 140
                    or not any('\u3400' <= ch <= '\u9fff' for ch in text)):
                raise ValueError(f"请填写第 {i} 段实际念出的中文，最多 140 字。")
            if len(raw) > MAX_FILE or raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
                raise ValueError(f"第 {i} 段需要 12 MiB 以内的 PCM WAV。")
            sha = hashlib.sha256(raw).hexdigest()
            if sha in seen:
                raise ValueError(f"第 {i} 段与前面的一段相同。")
            seen.add(sha)
            wav = work / f"{i}.wav"
            wav.write_bytes(raw)
            try:
                info = sf.info(wav)
            except Exception as exc:
                raise ValueError(f"第 {i} 段 WAV 无法读取。") from exc
            if (info.format not in ("WAV", "WAVEX") or info.subtype not in
                    ("PCM_16", "PCM_24", "PCM_32", "FLOAT", "PCM_U8")
                    or not 1 <= info.channels <= 2 or not 8000 <= info.samplerate <= 96000
                    or not info.samplerate <= info.frames <= 20 * info.samplerate):
                raise ValueError(f"第 {i} 段请用 1 至 20 秒、8 至 96 kHz 的单声道或双声道 PCM WAV。")
            rows.append(dict(sha256=sha, text=text.strip()))
        pairs = [(r["sha256"], r["text"]) for r in rows]
        signature = json.dumps(pairs, ensure_ascii=False, separators=(",", ":")).encode()
        key = 'v' + hashlib.sha256(signature).hexdigest()[:24]
        if not KEY.fullmatch(key):
            raise ValueError("登记标识无效。")
        dest = PROFILES / key
        if dest.exists():
            obj = profile_meta(dest)
            for s in ("a", "b"):
                checked(obj[s], obj[s + "_sha"])
            return dict(key=key, label=obj["label"], existing=True)
        req = json.dumps(dict(rows=rows, key=key, label=label.strip())).encode()
        cmd = [sys.executable, "-I", "-B", "-X", "utf8", str(WORKER)]
        with (work / "analysis.log").open("wb") as log:
            with subprocess.Popen(cmd, cwd=work, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=log, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as proc:
                proc.stdin.write(req)
                proc.stdin.close()
                for line in proc.stdout:
                    if progress:
                        progress(json.loads(line)["step"])
                code = proc.wait()
        if code:
            error = (work / "analysis.log").read_text(encoding="utf-8", errors="replace").splitlines()
            msg = error[-1].partition(": ")[2] if error and error[-1].startswith("ValueError: 第 ") else ""
            if os.environ.get("PYBOT_DEBUG") == "1":
                print("\n".join(error[-16:]), file=sys.stderr)
            raise ValueError(msg or "登记失败，请检查录音是否清楚，文稿和读音是否一致。")
        src = work / "new"
        stage = work / key
        src.rename(stage)
        obj = profile_meta(stage)
        for side in ("a", "b"):
            checked(obj[side], obj[side + "_sha"])
        low = json.loads((stage / "voice.json").read_bytes())["low_coverage"]
        if dest.exists():
            raise FileExistsError("同时登记了同一组录音，请刷新页面。")
        stage.rename(dest)
        return dict(key=key, label=obj["label"], existing=False, limited=low)
