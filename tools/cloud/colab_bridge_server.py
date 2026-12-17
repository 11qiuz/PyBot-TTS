"""Self-contained resumable Colab HTTP file bridge + optional cloudflared quick tunnel."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hmac
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import subprocess
import threading
import time
import urllib.parse
import urllib.request

NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")
TUNNEL_RE = re.compile(r"https://[a-z0-9-]+\.trycloudflare\.com")
CLOUDFLARED_URL = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"
_PYBOT_BRIDGE: BridgeHandle | None = None


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def _valid_name(name: str | None) -> str | None:
    if not name or name in {".", ".."} or not NAME_RE.fullmatch(name):
        return None
    return name


class BridgeHandle:
    """Lifecycle handle for the running bridge HTTP server and optional cloudflared tunnel."""

    def __init__(
        self,
        server: ThreadingHTTPServer,
        token: str,
        port: int,
        url: str,
        proc: subprocess.Popen[str] | None,
        timer: threading.Timer | None,
    ) -> None:
        self.server = server
        self.token = token
        self.port = port
        self.url = url
        self.proc = proc
        self.timer = timer
        self._stop_lock = threading.Lock()
        self._stopped = False

    def stop(self) -> None:
        with self._stop_lock:
            if self._stopped:
                return
            self._stopped = True
        if self.timer is not None:
            self.timer.cancel()
        try:
            self.server.shutdown()
            self.server.server_close()
        except Exception:
            pass
        if self.proc is not None and self.proc.poll() is None:
            try:
                self.proc.terminate()
                self.proc.wait(timeout=3)
            except Exception:
                try:
                    self.proc.kill()
                except Exception:
                    pass


def _make_handler(
    root_path: Path,
    drive_mirror: Path | None,
    drive_out_fallback: Path | None,
    token: str,
    get_handle,
):
    def _resolve_read(name: str) -> Path | None:
        p = root_path / name
        if p.is_file():
            return p
        if drive_out_fallback is not None:
            p2 = drive_out_fallback / name
            if p2.is_file():
                return p2
        return None

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

        def _send_json(self, code: int, payload: dict) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _auth_ok(self) -> bool:
            got = self.headers.get("X-Bridge-Token", "")
            if hmac.compare_digest(got, token):
                return True
            self._send_json(403, {"ok": False, "error": "forbidden"})
            return False

        def do_GET(self) -> None:  # noqa: N802
            if not self._auth_ok():
                return
            parsed = urllib.parse.urlparse(self.path)
            qs = urllib.parse.parse_qs(parsed.query)
            if parsed.path == "/health":
                files = sorted(p.name for p in root_path.iterdir() if p.is_file())
                self._send_json(200, {"ok": True, "root_dir": str(root_path), "files": files})
                return

            name = _valid_name((qs.get("name") or [None])[0])
            if name is None:
                self._send_json(400, {"ok": False, "error": "invalid name"})
                return
            target = _resolve_read(name)
            if target is None:
                self._send_json(404, {"ok": False, "error": "not found"})
                return

            if parsed.path == "/file_info":
                self._send_json(
                    200,
                    {"ok": True, "name": name, "size": target.stat().st_size, "sha256": _sha256_file(target)},
                )
                return

            if parsed.path == "/download":
                total = target.stat().st_size
                rng = self.headers.get("Range")
                start, end = 0, total - 1
                partial = False
                if rng:
                    m = re.fullmatch(r"bytes=(\d+)-(\d*)", rng.strip())
                    if not m:
                        self._send_json(416, {"ok": False, "error": "bad range"})
                        return
                    start = int(m.group(1))
                    end = int(m.group(2)) if m.group(2) else max(0, total - 1)
                    if total == 0 or start >= total or end < start:
                        self.send_response(416)
                        self.send_header("Content-Range", f"bytes */{total}")
                        self.send_header("Content-Length", "0")
                        self.end_headers()
                        return
                    end = min(end, total - 1)
                    partial = True
                length = max(0, end - start + 1) if total > 0 else 0
                self.send_response(206 if partial else 200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Accept-Ranges", "bytes")
                if partial:
                    self.send_header("Content-Range", f"bytes {start}-{end}/{total}")
                self.send_header("Content-Length", str(length))
                self.end_headers()
                if length > 0:
                    with target.open("rb") as f:
                        f.seek(start)
                        rem = length
                        while rem > 0:
                            chunk = f.read(min(1024 * 1024, rem))
                            if not chunk:
                                break
                            self.wfile.write(chunk)
                            rem -= len(chunk)
                return

            self._send_json(404, {"ok": False, "error": "unknown endpoint"})

        def do_POST(self) -> None:  # noqa: N802
            if not self._auth_ok():
                return
            parsed = urllib.parse.urlparse(self.path)
            qs = urllib.parse.parse_qs(parsed.query)
            if parsed.path == "/stop":
                self._send_json(200, {"ok": True, "stopping": True})
                h = get_handle()
                if h is not None:
                    threading.Thread(target=h.stop, daemon=True).start()
                return

            name = _valid_name((qs.get("name") or [None])[0])
            if name is None:
                self._send_json(400, {"ok": False, "error": "invalid name"})
                return
            part_path = root_path / f"{name}.part"
            final_path = root_path / name

            if parsed.path == "/upload_chunk":
                try:
                    offset = int((qs.get("offset") or ["0"])[0])
                    n_bytes = int(self.headers.get("Content-Length", "0"))
                except ValueError:
                    self._send_json(400, {"ok": False, "error": "bad offset or content-length"})
                    return
                if offset < 0 or n_bytes < 0:
                    self._send_json(400, {"ok": False, "error": "negative offset or length"})
                    return
                data = self.rfile.read(n_bytes) if n_bytes > 0 else b""
                if len(data) != n_bytes:
                    self._send_json(400, {"ok": False, "error": "short read"})
                    return
                if offset == 0:
                    with part_path.open("wb") as f:
                        f.write(data)
                else:
                    if not part_path.is_file() or part_path.stat().st_size < offset:
                        self._send_json(409, {"ok": False, "error": "offset exceeds existing part size"})
                        return
                    with part_path.open("r+b") as f:
                        f.seek(offset)
                        f.write(data)
                self._send_json(200, {"ok": True, "written": len(data), "offset_end": offset + len(data)})
                return

            if parsed.path == "/upload_finish":
                expected_sha = ((qs.get("sha256") or [""])[0]).strip().lower()
                if not part_path.is_file():
                    self._send_json(404, {"ok": False, "error": "missing part file"})
                    return
                actual_sha = _sha256_file(part_path).lower()
                if expected_sha and actual_sha != expected_sha:
                    self._send_json(400, {"ok": False, "error": "sha256 mismatch", "actual": actual_sha})
                    return
                os.replace(part_path, final_path)
                mirrored_to = None
                if drive_mirror is not None:
                    drive_mounted = drive_mirror.parent.is_dir() or Path("/content/drive/MyDrive").is_dir()
                    if drive_mounted:
                        drive_mirror.mkdir(parents=True, exist_ok=True)
                        dst = drive_mirror / name
                        shutil.copy2(final_path, dst)
                        mirrored_to = str(dst)
                self._send_json(
                    200,
                    {
                        "ok": True,
                        "name": name,
                        "size": final_path.stat().st_size,
                        "sha256": actual_sha,
                        "mirrored_to": mirrored_to,
                    },
                )
                return

            self._send_json(404, {"ok": False, "error": "unknown endpoint"})

    return Handler


def _ensure_cloudflared(bin_path: Path = Path("/tmp/cloudflared")) -> Path:
    if bin_path.is_file() and bin_path.stat().st_size > 1_000_000:
        os.chmod(bin_path, 0o755)
        return bin_path
    tmp_path = bin_path.with_suffix(".tmp")
    urllib.request.urlretrieve(CLOUDFLARED_URL, str(tmp_path))
    os.chmod(tmp_path, 0o755)
    os.replace(tmp_path, bin_path)
    return bin_path


def _drain_stream(stream) -> None:
    try:
        for _ in stream:
            pass
    except Exception:
        pass


def start_bridge(
    root_dir: str | Path = "/content",
    drive_mirror_dir: str | Path | None = "/content/drive/MyDrive/pybot_p9/inputs",
    drive_out_fallback: str | Path | None = "/content/drive/MyDrive/pybot_p9_phase1_out",
    max_lifetime_s: int = 900,
    launch_cloudflared: bool = True,
) -> BridgeHandle:
    """Start the resumable HTTP bridge server (and optional cloudflared quick tunnel)."""
    global _PYBOT_BRIDGE
    if _PYBOT_BRIDGE is not None:
        _PYBOT_BRIDGE.stop()
        _PYBOT_BRIDGE = None

    root_path = Path(root_dir)
    root_path.mkdir(parents=True, exist_ok=True)
    mirror_path = Path(drive_mirror_dir) if drive_mirror_dir else None
    out_fallback = Path(drive_out_fallback) if drive_out_fallback else None
    token = secrets.token_hex(24)

    holder: list[BridgeHandle] = []
    handler = _make_handler(root_path, mirror_path, out_fallback, token, lambda: holder[0] if holder else None)
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = int(server.server_address[1])
    threading.Thread(target=server.serve_forever, daemon=True).start()

    proc: subprocess.Popen[str] | None = None
    url = f"http://127.0.0.1:{port}"
    if launch_cloudflared:
        cf_bin = _ensure_cloudflared()
        proc = subprocess.Popen(
            [str(cf_bin), "tunnel", "--url", f"http://127.0.0.1:{port}", "--no-autoupdate"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        deadline = time.monotonic() + 35.0
        found_url = None
        stderr_lines: list[str] = []
        assert proc.stderr is not None
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                break
            line = proc.stderr.readline()
            if not line:
                time.sleep(0.1)
                continue
            stderr_lines.append(line.strip())
            m = TUNNEL_RE.search(line)
            if m:
                found_url = m.group(0)
                break
        if not found_url:
            proc.terminate()
            server.shutdown()
            server.server_close()
            raise RuntimeError(f"cloudflared tunnel URL timeout; tail={stderr_lines[-8:]}")
        url = found_url
        threading.Thread(target=_drain_stream, args=(proc.stderr,), daemon=True).start()

    timer: threading.Timer | None = None
    handle = BridgeHandle(server=server, token=token, port=port, url=url, proc=proc, timer=None)
    if max_lifetime_s and max_lifetime_s > 0:
        timer = threading.Timer(max_lifetime_s, handle.stop)
        timer.daemon = True
        timer.start()
        handle.timer = timer

    holder.append(handle)
    _PYBOT_BRIDGE = handle
    print(f"[PYBOT_BRIDGE_READY] URL={url} TOKEN={token} PORT={port}", flush=True)
    return handle


if __name__ == "__main__":
    start_bridge()
