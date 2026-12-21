"""Local, reference-only Mandarin cloning using the W79d direct research path."""
from __future__ import annotations

import argparse
import base64
import binascii
import io
import json
import re
import sys
import tempfile
import wave
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRAJECTORY = ROOT / "exp_20_pybot_larynx/samples/zh_nat_p9/trajectory"
MAX_WAV = 12 * 1024**2
MAX_BODY = MAX_WAV * 4 // 3 + 8192
ENGINE = "W79d-direct-read"
REQUIRED_FILES = (
    *(TRAJECTORY / voice / name for voice in ("bz", "male") for name in ("units.npz", "frames.npy")),
    TRAJECTORY / "phrasing/train-v1.npz",
    ROOT.parent / "pybot_singer/__init__.py",
    ROOT.parent / "pybot_singer/singer_engine.py",
    ROOT.parent / "pybot_singer/performance/source.py",
)


class MissingAssets(FileNotFoundError):
    pass


def preflight():
    missing = [p.relative_to(ROOT.parent).as_posix() for p in REQUIRED_FILES if not p.is_file()]
    if missing:
        raise MissingAssets("缺少 W79d 运行资源：" + "、".join(missing))


def validate(wav, text):
    if not isinstance(text, str) or not 1 <= len(text.strip()) <= 140:
        raise ValueError("请输入 1–140 字的普通话台词。")
    if not re.search(r"[\u3400-\u9fff]", text) or "[" in text or "]" in text or "**" in text:
        raise ValueError("请输入普通中文文本，不加读音或表演标签。")
    if not 0 < len(wav) <= MAX_WAV:
        raise ValueError("请上传不超过 12 MiB 的 WAV。")
    try:
        with wave.open(io.BytesIO(wav)) as source:
            rate = source.getframerate()
            frames = source.getnframes()
            block = source.getnchannels() * source.getsampwidth()
            if (source.getnchannels() not in (1, 2) or source.getsampwidth() not in (2, 3, 4)
                    or not 8000 <= rate <= 96000 or not 3 * rate <= frames <= 60 * rate
                    or frames * block > len(wav) or len(source.readframes(frames)) != frames * block):
                raise ValueError("需要 3–60 秒、单声道或双声道的完整 PCM WAV。")
    except (wave.Error, EOFError) as exc:
        raise ValueError("需要 PCM WAV，不支持 MP3 或压缩 WAV。") from exc


def render(wav, text):
    validate(wav, text)
    preflight()
    for path in (str(ROOT.parent), str(ROOT / "legacy")):
        if path not in sys.path:
            sys.path.insert(0, path)
    # Delay importing the engine so the UI can explain unavailable assets.
    from tools.naturalness.segment_study import direct, speak

    with tempfile.TemporaryDirectory(prefix="pybot-ref-") as folder:
        ref = Path(folder) / "reference.wav"
        ref.write_bytes(wav)
        result = direct.Actor((ref,)).speak(text.strip(), diction=speak.preset("read"), seed=6391)
        if result.receipt.get("path") != "direct" or result.receipt.get("version") != "W79":
            raise RuntimeError("没有走 W79d 直出路径，拒绝回退到旧版。")
        output = Path(folder) / "result.wav"
        result.save(output)
        return output.read_bytes()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass  # Do not log reference filenames or texts.

    def reply(self, status, content, mime):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(content)

    def fail(self, status, message):
        self.reply(status, json.dumps({"error": message}, ensure_ascii=False).encode(), "application/json")

    def same_site(self):
        host = f"127.0.0.1:{self.server.server_port}"
        return (self.headers.get("Host") == host
                and self.headers.get("Origin") in (None, f"http://{host}"))

    def do_GET(self):
        if self.path != "/" or not self.same_site():
            self.fail(404, "页面不存在。")
            return
        self.reply(200, Path(__file__).with_name("index.html").read_bytes(), "text/html; charset=utf-8")

    def do_POST(self):
        if self.path != "/synthesize" or not self.same_site():
            self.fail(403, "只接受本机页面的合成请求。")
            return
        if self.headers.get_content_type() != "application/json":
            self.fail(415, "请求格式无效。")
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= MAX_BODY:
                raise ValueError("参考音频太大或未上传。")
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload, dict) or not isinstance(payload.get("wav"), str):
                raise ValueError("请选择参考 WAV。")
            wav = base64.b64decode(payload["wav"], validate=True)
            result = render(wav, payload.get("text"))
        except (ValueError, binascii.Error):
            # Do not echo arbitrary payload or Python decoder exception details.
            self.fail(400, "合成失败：检查文字和参考 WAV，建议用 10–30 秒干净的单人录音。")
            return
        except MissingAssets as exc:
            self.fail(503, str(exc))
            return
        except (ImportError, OSError, RuntimeError) as exc:
            message = "运行资源或依赖未就绪。请看终端和快速开始。"
            print(f"{ENGINE}: {type(exc).__name__}: {exc}", flush=True)
            self.fail(503, message)
            return
        self.reply(200, result, "audio/wav")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", type=int, default=8766)
    p.add_argument("--no-browser", action="store_true")
    p.add_argument("--check-assets", action="store_true", help="列出缺失的运行资源，不启动服务。")
    p.add_argument("--reference", type=Path)
    p.add_argument("--text")
    p.add_argument("--out", type=Path)
    a = p.parse_args(argv)
    if a.check_assets:
        try:
            preflight()
        except MissingAssets as exc:
            p.error(str(exc))
        print("已找到预检文件；尚未验证实际合成。")
        return
    if a.reference is not None or a.text is not None or a.out is not None:
        if a.reference is None or a.text is None or a.out is None:
            p.error("--reference、--text、--out 必须一起指定。")
        if a.out.suffix.lower() != ".wav" or a.out.exists() or a.out.resolve() == a.reference.resolve():
            p.error("--out 必须是一个尚不存在的 WAV 文件。")
        try:
            with a.reference.open("rb") as src:
                audio = render(src.read(MAX_WAV + 1), a.text)
            with a.out.open("xb") as dest:
                dest.write(audio)
        except (ValueError, ImportError, OSError, RuntimeError) as exc:
            p.error(str(exc))
        print(f"{ENGINE} → {a.out}")
        return
    if not 0 <= a.port <= 65535:
        p.error("无效端口。")
    with HTTPServer(("127.0.0.1", a.port), Handler) as server:
        url = f"http://127.0.0.1:{server.server_port}/"
        print(f"{ENGINE}: {url}", flush=True)
        if not a.no_browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
