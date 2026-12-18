"""Loopback-only studio with a CLI for scripted renders and offline checks."""
from __future__ import annotations

import argparse
import base64
from datetime import datetime
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import secrets
import sys
from threading import Lock, Timer
import traceback
import wave
import webbrowser

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for folder in (ROOT, ROOT / "legacy"):
    if str(folder) not in sys.path:
        sys.path.append(str(folder))
for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np

PUBLIC = {"female": "标准女声", "male": "标准男声", "clone": "我的参考声线"}
MAX_WAV = 12 * 1024 * 1024
RATE = 24000


def encode(y):
    data = np.asarray(y, dtype=np.float64)
    if (data.ndim != 1 or not len(data) or not np.isfinite(data).all()
            or not 1e-5 < np.max(np.abs(data)) < 1):
        raise ValueError("输出为空、削波或含无效采样。请换一句台词。")
    pcm = np.rint(data * (1 << 23)).clip(-(1 << 23), (1 << 23) - 1).astype("<i4")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as out:
        out.setparams((1, 3, RATE, 0, "NONE", "not compressed"))
        out.writeframes(pcm.view(np.uint8).reshape(-1, 4)[:, :3].tobytes())
    return buf.getvalue()


class Studio:
    def __init__(self, folder):
        self.folder = Path(folder).resolve()
        self.voices = PUBLIC
        self.limit = 240
        self.lock = Lock()
        self.engine = None

    def prepare(self):
        if self.engine is None:
            from portable.reader import Reader
            self.engine = Reader()

    def run(self, text, key, seed=14401, gap=None, reference=None):
        if not isinstance(text, str) or not 0 < len(text.strip()) <= self.limit:
            raise ValueError(f"请输入 1 到 {self.limit} 个字符。")
        text = text.strip()
        if not isinstance(key, str) or key not in self.voices:
            raise ValueError("请先选择一条声线。")
        if type(seed) is not int or not 2026 <= seed <= 9999999:
            raise ValueError("种子超出允许范围。")
        if gap is not None and (type(gap) is not int or gap % 5 or not 5 <= gap <= 2000):
            raise ValueError("停顿可留空，或使用 5 至 2000 毫秒内 5 的倍数。")
        if reference is not None and (key != "clone" or len(reference) > MAX_WAV):
            raise ValueError("建声仅接受一份不超过 12 MB 的参考 WAV。")
        if not self.lock.acquire(blocking=False):
            raise ValueError("上一句还在合成，请等它完成。")
        try:
            self.prepare()
            samples, receipt = self.engine.render(text, key, seed, gap, reference)
            audio = encode(samples)
            name = datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + key + "-" + secrets.token_hex(4)
            meta = dict(receipt, text=text, voice=key, seed=seed, gap_ms=gap, rate=RATE,
                        samples=len(samples), sha256=hashlib.sha256(audio).hexdigest(), file=name + ".wav")
            line = json.dumps(meta, ensure_ascii=False, indent=2, allow_nan=False)
            self.folder.mkdir(parents=True, exist_ok=True)
            with (self.folder / meta["file"]).open("xb") as file:
                file.write(audio)
            with (self.folder / (name + ".json")).open("x", encoding="utf-8") as file:
                file.write(line + "\n")
            return meta, audio
        finally:
            self.lock.release()


def make_server(studio):
    ticket = secrets.token_urlsafe(24)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, code, value):
            page = isinstance(value, str)
            content = value if page else json.dumps(value, ensure_ascii=False)
            data = content.encode("utf-8")
            self.send_response(code)
            media = "text/html" if page else "application/json"
            self.send_header("Content-Type", media + "; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy",
                             "default-src 'none'; connect-src 'self'; media-src blob:; "
                             "style-src 'unsafe-inline'; script-src 'unsafe-inline'; frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(data)

        def allowed(self):
            host, port = self.server.server_address[:2]
            return (self.headers.get("Host") == f"{host}:{port}" and
                    self.headers.get("Origin") in (None, f"http://{host}:{port}"))

        def do_GET(self):
            if not self.allowed():
                return self.reply(403, {"error": "需要本地访问。"})
            if self.path != "/":
                return self.reply(404, {})
            config = dict(ticket=ticket, voices=studio.voices, limit=studio.limit)
            html = (HERE / "studio.html").read_text(encoding="utf-8")
            self.reply(200, html.replace("__SETTINGS__", json.dumps(config, ensure_ascii=False)))

        def do_POST(self):
            if (self.path != "/render" or not self.allowed()
                    or self.headers.get("X-Studio") != ticket
                    or self.headers.get_content_type() != "application/json"):
                return self.reply(403, {"error": "请使用当前启动窗口里的本机网址。"})
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= MAX_WAV * 4 // 3 + 8192:
                    return self.reply(413, {"error": "请求过大，请换一段短录音。"})
                req = json.loads(self.rfile.read(size))
                if not isinstance(req, dict) or not isinstance(req.get("wav", ""), str):
                    raise ValueError("无效的请求。")
                data = base64.b64decode(req["wav"], validate=True) if req.get("wav") else None
                meta, audio = studio.run(req.get("text"), req.get("voice"), req.get("seed"),
                                         req.get("gap"), data)
                result = dict(meta, audio=base64.b64encode(audio).decode("ascii"))
            except ValueError as exc:
                return self.reply(400, {"error": str(exc)})
            except Exception:
                traceback.print_exc()
                return self.reply(500, {"error": "合成未完成，详情见启动窗口。请检查解压是否完整。"})
            self.reply(200, result)

    return ThreadingHTTPServer(("127.0.0.1", 0), Handler)


def main():
    ap = argparse.ArgumentParser(description="PyBot-TTS 本机试读")
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--text")
    ap.add_argument("--voice", choices=tuple(PUBLIC))
    ap.add_argument("--seed", type=int, default=14401)
    ap.add_argument("--gap-ms", type=int)
    ap.add_argument("--reference", type=Path)
    ap.add_argument("--out", type=Path, default=Path.cwd() / "output")
    args = ap.parse_args()
    studio = Studio(args.out)
    if args.text is not None:
        key = args.voice or ("clone" if args.reference else next(iter(studio.voices)))
        if args.reference and args.reference.stat().st_size > MAX_WAV:
            ap.error("参考 WAV 最大 12 MB。")
        data = args.reference.read_bytes() if args.reference else None
        meta, _ = studio.run(args.text, key, args.seed, args.gap_ms, data)
        print(json.dumps(meta, ensure_ascii=False), flush=True)
        return
    with make_server(studio) as server:
        url = "http://127.0.0.1:%d/" % server.server_port
        print("PyBot-TTS  P8", flush=True)
        print("本机地址  " + url, flush=True)
        print("输出目录  " + str(studio.folder.resolve()), flush=True)
        print("使用中请保留窗口，按 Ctrl+C 退出。", flush=True)
        if not args.no_browser:
            Timer(0.4, webbrowser.open, args=(url,)).start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
