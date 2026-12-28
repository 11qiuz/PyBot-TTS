"""PyBot local workshop. A loopback page or direct command line."""
from __future__ import annotations

import argparse
import base64
import hmac
import json
import os
from pathlib import Path
import secrets
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[var] = "1"

from speech import Engine, voices
from speech.api import export, loads
from register import analyze


class Studio:
    def __init__(self):
        self.engine = None
        self.lock = threading.Lock()
        self.progress = ""

    def close(self):
        if self.engine is not None:
            self.engine.close()
            self.engine = None

    def step(self, text):
        self.progress = text

    def render(self, key, score):
        if not isinstance(score, dict) or not isinstance(score.get("text"), str):
            raise ValueError("请填写普通话台词。")
        if not 1 <= len(score["text"].strip()) <= 240:
            raise ValueError("每次请填 1 至 240 个字符。")
        if not isinstance(key, str) or key not in voices():
            raise ValueError("没有找到这条声线，请刷新。")
        if self.engine is None:
            self.step("准备发音表")
            self.engine = Engine()
        self.step("正在生成声音")
        try:
            return self.engine.render(key, score, lambda i, n: self.step(f"已完成 {i} / {n} 段"))
        except (BrokenPipeError, EOFError, OSError):
            self.close()
            raise

    def handle(self, action, body):
        if action == "/status":
            return {"progress": self.progress}
        if action == "/info":
            return {"voices": voices(), "example": json.loads((ROOT / "example.json").read_bytes())}
        if not self.lock.acquire(blocking=False):
            raise ValueError("正在处理上一次操作，请稍等。")
        try:
            if action == "/read":
                audio, trace = self.render(body["voice"], body["score"])
                return {"audio": base64.b64encode(audio).decode("ascii"), "trace": trace}
            if action == "/enroll":
                if body.get("consent") is not True or len(body["clips"]) != 5:
                    raise ValueError("请确认有权使用这五段录音。")
                self.step("核对五段录音")
                clips = [(base64.b64decode(x["audio"], validate=True), x["text"]) for x in body["clips"]]
                item = analyze(body["label"], clips, self.step)
                self.close()
                return {"item": item, "voices": voices()}
            raise ValueError("未知操作。")
        finally:
            self.progress = ""
            self.lock.release()


class Page(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"

    def log_message(self, *args):
        pass

    def check_host(self):
        if self.headers.get("Host") != self.server.address:
            return False
        origin = self.headers.get("Origin")
        return origin is None or origin == "http://" + self.server.address

    def reply(self, status, content, mime="application/json; charset=utf-8"):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", "default-src 'self'; media-src 'self' blob:; "
                         "img-src 'self' data:; style-src 'self' 'unsafe-inline'; "
                         "object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'none'")
        self.end_headers()
        try:
            self.wfile.write(content)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_GET(self):
        pages = {"/": ("index.html", "text/html"), "/app.css": ("app.css", "text/css"),
                 "/ui.js": ("ui.js", "text/javascript")}
        if not self.check_host() or self.path not in pages:
            return self.reply(404, b"{}")
        name, mime = pages[self.path]
        return self.reply(200, (ROOT / "page" / name).read_bytes(), mime + "; charset=utf-8")

    def do_POST(self):
        if (not self.check_host() or self.headers.get("Origin") != "http://" + self.server.address
                or not hmac.compare_digest(self.headers.get("X-Studio-Key", "").encode(), self.server.key.encode())
                or self.headers.get_content_type() != "application/json"):
            return self.reply(403, b"{}")
        try:
            limit = 81 << 20 if self.path == "/enroll" else 65536
            size = int(self.headers["Content-Length"])
            if not 1 <= size <= limit:
                raise ValueError("这次提交的内容太长。")
            self.connection.settimeout(40)
            obj = loads(self.rfile.read(size).decode("utf-8"))
            if not isinstance(obj, dict):
                raise ValueError("需要一个 JSON 对象。")
            value = self.server.studio.handle(self.path, obj)
            data = json.dumps(value, ensure_ascii=False, allow_nan=False).encode()
            self.reply(200, data)
        except Exception as exc:
            if os.environ.get("PYBOT_DEBUG") == "1":
                import traceback
                traceback.print_exc()
            issue = str(exc) if isinstance(exc, ValueError) and str(exc) else "请核对台词、录音和表演参数。"
            self.reply(400, json.dumps({"error": issue}, ensure_ascii=False).encode())


def serve(studio, browser):
    with ThreadingHTTPServer(("127.0.0.1", 0), Page) as http:
        http.studio = studio
        http.address = "127.0.0.1:" + str(http.server_port)
        http.key = secrets.token_urlsafe(24)
        url = "http://" + http.address + "/#" + http.key
        print("声带工坊已启动。请保留此窗口，退出时按 Ctrl+C。")
        print("若浏览器没有打开，请复制下面的本机地址。", flush=True)
        print(url, flush=True)
        if browser:
            try:
                webbrowser.open(url)
            except OSError:
                pass
        try:
            http.serve_forever()
        except KeyboardInterrupt:
            pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--voices", action="store_true")
    group.add_argument("--text")
    group.add_argument("--score", type=Path)
    group.add_argument("--enroll", type=Path, help="Five local file/text pairs in JSON")
    parser.add_argument("--name", default="我的声线")
    parser.add_argument("--voice", default="alto")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--no-browser", action="store_true")
    opts = parser.parse_args()
    studio = Studio()
    try:
        if opts.voices:
            value = voices()
        elif opts.enroll:
            rows = loads(opts.enroll.read_text(encoding="utf-8-sig"))
            if not isinstance(rows, list) or len(rows) != 5:
                raise ValueError("需要五个 file 和 text 对象。")
            clips = []
            for row in rows:
                f = (opts.enroll.parent / row["file"]).resolve(strict=True)
                if f.suffix.lower() != ".wav" or f.stat().st_size > 12 << 20 or f.drive.startswith("\\\\"):
                    raise ValueError("只使用本机 12 MiB 以内的 WAV 文件。")
                clips.append((f.read_bytes(), row["text"]))
            value = analyze(opts.name, clips, lambda t: print(t, file=sys.stderr, flush=True))
        elif opts.text is not None or opts.score:
            item = (loads(opts.score.read_text(encoding="utf-8-sig")) if opts.score
                    else {"voice": opts.voice, "score": {"text": opts.text}})
            pair = studio.render(item["voice"], item["score"])
            folder = export(pair, opts.out)
            value = {"wav": str(folder / "voice.wav"), "seconds": pair[1]["seconds"],
                     "sha256": pair[1]["sha256"]}
        else:
            serve(studio, not opts.no_browser)
            return 0
        print(json.dumps(value, ensure_ascii=False))
        return 0
    except Exception as exc:
        print(f"无法完成操作。{exc}", file=sys.stderr)
        return 1
    finally:
        studio.close()


if __name__ == "__main__":
    sys.exit(main())
