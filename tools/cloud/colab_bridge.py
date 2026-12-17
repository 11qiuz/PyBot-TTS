"""Workspace-local resumable HTTP client for colab_bridge_server."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import sys
import threading
import time
import urllib.parse

import requests

DEFAULT_PROXY = "http://127.0.0.1:7892"


def _make_session(proxy: str | None) -> requests.Session:
    sess = requests.Session()
    # Ignore global environment proxy settings so domestic/global config is never touched.
    sess.trust_env = False
    if proxy:
        sess.proxies = {"http": proxy, "https": proxy}
    else:
        sess.proxies = {}
    return sess


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def _request_with_retry(
    sess: requests.Session,
    method: str,
    url: str,
    token: str,
    retries: int = 6,
    **kwargs,
) -> requests.Response:
    headers = dict(kwargs.pop("headers", {}) or {})
    headers["X-Bridge-Token"] = token
    headers.setdefault("X-Pinggy-No-Screen", "true")
    timeout = kwargs.pop("timeout", 60)
    last_exc: Exception | None = None
    for attempt in range(max(1, retries)):
        try:
            resp = sess.request(method, url, headers=headers, timeout=timeout, **kwargs)
            if resp.status_code < 500:
                resp.raise_for_status()
                return resp
            last_exc = requests.HTTPError(f"{resp.status_code} {resp.text[:200]}", response=resp)
        except requests.RequestException as exc:
            last_exc = exc
            if getattr(getattr(exc, "response", None), "status_code", 500) < 500 and isinstance(exc, requests.HTTPError):
                raise
        if attempt + 1 < retries:
            time.sleep(min(8.0, 0.5 * (2**attempt)))
    assert last_exc is not None
    raise last_exc


def check_health(url: str, token: str, proxy: str | None = DEFAULT_PROXY) -> dict:
    base = url.rstrip("/")
    with _make_session(proxy) as sess:
        return _request_with_retry(sess, "GET", f"{base}/health", token, retries=3).json()


def stop_bridge(url: str, token: str, proxy: str | None = DEFAULT_PROXY) -> dict:
    base = url.rstrip("/")
    with _make_session(proxy) as sess:
        return _request_with_retry(sess, "POST", f"{base}/stop", token, retries=2).json()


def upload_file(
    url: str,
    token: str,
    file_path: str | Path,
    remote_name: str | None = None,
    chunk_mb: float = 4.0,
    retries: int = 6,
    proxy: str | None = DEFAULT_PROXY,
) -> dict:
    """Upload a local file in resumable chunks and verify remote SHA-256."""
    src = Path(file_path)
    if not src.is_file():
        raise FileNotFoundError(src)
    name = remote_name or src.name
    size = src.stat().st_size
    sha256 = _sha256_file(src)
    chunk_bytes = max(1024, int(chunk_mb * 1024 * 1024))
    base = url.rstrip("/")
    q_name = urllib.parse.quote(name, safe="")

    with _make_session(proxy) as sess, src.open("rb") as f:
        offset = 0
        while True:
            data = f.read(chunk_bytes)
            if not data and offset > 0:
                break
            _request_with_retry(
                sess,
                "POST",
                f"{base}/upload_chunk?name={q_name}&offset={offset}",
                token,
                retries=retries,
                data=data,
                headers={"Content-Type": "application/octet-stream"},
            )
            offset += len(data)
            print(f"[Upload] {name}: {offset}/{size} bytes ({100.0 * offset / max(1, size):.1f}%)", flush=True)
            if size == 0:
                break
        res = _request_with_retry(
            sess,
            "POST",
            f"{base}/upload_finish?name={q_name}&sha256={sha256}",
            token,
            retries=retries,
        ).json()
    if not res.get("ok") or res.get("sha256") != sha256 or int(res.get("size", -1)) != size:
        raise RuntimeError(f"Upload verification failed: {res}")
    return res


def download_file(
    url: str,
    token: str,
    remote_name: str,
    out_path: str | Path,
    chunk_mb: float = 4.0,
    retries: int = 6,
    proxy: str | None = DEFAULT_PROXY,
    workers: int = 1,
) -> dict:
    """Download a remote file using HTTP Range resume via <out>.part and verify SHA-256."""
    dst = Path(out_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_name(f"{dst.name}.part")
    done_meta = dst.with_name(f"{dst.name}.part.done.json")
    chunk_bytes = max(1024, int(chunk_mb * 1024 * 1024))
    base = url.rstrip("/")
    q_name = urllib.parse.quote(remote_name, safe="")
    t_start = time.perf_counter()

    with _make_session(proxy) as sess:
        info = _request_with_retry(sess, "GET", f"{base}/file_info?name={q_name}", token, retries=retries).json()
        total = int(info["size"])
        expected_sha = str(info["sha256"]).lower()

        if workers <= 1:
            offset = part.stat().st_size if part.is_file() else 0
            if offset > total:
                part.unlink()
                offset = 0
            with part.open("ab" if offset > 0 else "wb") as f:
                while offset < total:
                    end = min(total - 1, offset + chunk_bytes - 1)
                    resp = _request_with_retry(
                        sess,
                        "GET",
                        f"{base}/download?name={q_name}",
                        token,
                        retries=retries,
                        headers={"Range": f"bytes={offset}-{end}"},
                    )
                    payload = resp.content
                    if len(payload) != (end - offset + 1):
                        raise RuntimeError(f"Short range response: got {len(payload)}, expected {end - offset + 1}")
                    f.write(payload)
                    f.flush()
                    offset += len(payload)
                    mbps = (offset / 1048576.0) / max(1e-3, time.perf_counter() - t_start)
                    print(
                        f"[Download] {remote_name}: {offset}/{total} bytes ({100.0 * offset / max(1, total):.1f}%, {mbps:.2f} MB/s)",
                        flush=True,
                    )
        else:
            ranges = [(s, min(total - 1, s + chunk_bytes - 1)) for s in range(0, total, chunk_bytes)]
            done_set: set[int] = set()
            if part.is_file() and part.stat().st_size == total and done_meta.is_file():
                try:
                    meta = json.loads(done_meta.read_text(encoding="utf-8"))
                    if meta.get("sha256") == expected_sha and int(meta.get("total", -1)) == total and int(meta.get("chunk_bytes", -1)) == chunk_bytes:
                        done_set = set(int(x) for x in meta.get("done", []))
                except Exception:
                    done_set = set()
            if not done_set:
                with part.open("wb") as f:
                    f.truncate(total)
            write_lock = threading.Lock()
            done_bytes = sum((ranges[i][1] - ranges[i][0] + 1) for i in done_set if i < len(ranges))
            todo_idx = [i for i in range(len(ranges)) if i not in done_set]
            tls = threading.local()

            def _get_sess() -> requests.Session:
                s_loc = getattr(tls, "sess", None)
                if s_loc is None:
                    s_loc = _make_session(proxy)
                    tls.sess = s_loc
                return s_loc

            def _fetch_one(idx: int) -> tuple[int, int]:
                st, en = ranges[idx]
                exp_len = en - st + 1
                s_loc = _get_sess()
                resp = _request_with_retry(
                    s_loc,
                    "GET",
                    f"{base}/download?name={q_name}",
                    token,
                    retries=retries,
                    headers={"Range": f"bytes={st}-{en}"},
                )
                payload = resp.content
                if len(payload) != exp_len:
                    raise RuntimeError(f"Short range response for chunk {idx}: got {len(payload)}, expected {exp_len}")
                with write_lock:
                    with part.open("r+b") as f:
                        f.seek(st)
                        f.write(payload)
                    done_set.add(idx)
                    if len(done_set) % 8 == 0 or len(done_set) == len(ranges):
                        done_meta.write_text(
                            json.dumps({"sha256": expected_sha, "total": total, "chunk_bytes": chunk_bytes, "done": sorted(done_set)}),
                            encoding="utf-8",
                        )
                return idx, exp_len

            new_bytes = 0
            with ThreadPoolExecutor(max_workers=int(workers)) as ex:
                futs = [ex.submit(_fetch_one, i) for i in todo_idx]
                for fut in as_completed(futs):
                    _, n_b = fut.result()
                    done_bytes += n_b
                    new_bytes += n_b
                    if len(done_set) % 4 == 0 or done_bytes >= total:
                        mbps = (new_bytes / 1048576.0) / max(1e-3, time.perf_counter() - t_start)
                        print(
                            f"[Download x{workers}] {remote_name}: {done_bytes}/{total} bytes ({100.0 * done_bytes / max(1, total):.1f}%, {mbps:.2f} MB/s)",
                            flush=True,
                        )

    actual_sha = _sha256_file(part).lower()
    if actual_sha != expected_sha:
        raise RuntimeError(f"Download SHA-256 mismatch: expected={expected_sha}, actual={actual_sha}")
    os.replace(part, dst)
    if done_meta.is_file():
        done_meta.unlink()
    return {"ok": True, "path": str(dst), "size": total, "sha256": actual_sha}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="PyBot Colab resumable bridge client")
    sub = parser.add_subparsers(dest="cmd", required=True)

    def _add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--url", required=True)
        p.add_argument("--token", required=True)
        p.add_argument("--proxy", default=DEFAULT_PROXY, help="HTTP proxy URL (empty string for direct)")

    _add_common(sub.add_parser("health"))
    _add_common(sub.add_parser("stop"))

    p_up = sub.add_parser("upload")
    _add_common(p_up)
    p_up.add_argument("--file", required=True)
    p_up.add_argument("--remote-name", default=None)
    p_up.add_argument("--chunk-mb", type=float, default=4.0)
    p_up.add_argument("--retries", type=int, default=6)

    p_dl = sub.add_parser("download")
    _add_common(p_dl)
    p_dl.add_argument("--name", required=True)
    p_dl.add_argument("--out", required=True)
    p_dl.add_argument("--chunk-mb", type=float, default=4.0)
    p_dl.add_argument("--retries", type=int, default=6)
    p_dl.add_argument("--workers", type=int, default=1)

    args = parser.parse_args(argv)
    proxy = args.proxy if args.proxy else None
    if args.cmd == "health":
        res = check_health(args.url, args.token, proxy=proxy)
    elif args.cmd == "stop":
        res = stop_bridge(args.url, args.token, proxy=proxy)
    elif args.cmd == "upload":
        res = upload_file(
            args.url,
            args.token,
            args.file,
            remote_name=args.remote_name,
            chunk_mb=args.chunk_mb,
            retries=args.retries,
            proxy=proxy,
        )
    else:
        res = download_file(
            args.url,
            args.token,
            args.name,
            args.out,
            chunk_mb=args.chunk_mb,
            retries=args.retries,
            proxy=proxy,
            workers=args.workers,
        )
    print(res, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
