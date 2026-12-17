"""Loopback unit tests for colab_bridge_server and colab_bridge client."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import pytest
import requests

from tools.cloud.colab_bridge import check_health, download_file, stop_bridge, upload_file
from tools.cloud.colab_bridge_server import start_bridge


@pytest.fixture()
def bridge_env(tmp_path: Path):
    root_dir = tmp_path / "content"
    mirror_parent = tmp_path / "drive"
    mirror_parent.mkdir(parents=True, exist_ok=True)
    mirror_dir = mirror_parent / "inputs"
    handle = start_bridge(
        root_dir=root_dir,
        drive_mirror_dir=mirror_dir,
        drive_out_fallback=tmp_path / "drive_out",
        max_lifetime_s=120,
        launch_cloudflared=False,
    )
    try:
        yield handle, root_dir, mirror_dir, tmp_path
    finally:
        handle.stop()


def test_bad_or_missing_token_returns_403(bridge_env) -> None:
    handle, *_ = bridge_env
    sess = requests.Session()
    sess.trust_env = False
    assert sess.get(f"{handle.url}/health", timeout=5).status_code == 403
    assert sess.get(f"{handle.url}/health", headers={"X-Bridge-Token": "wrong"}, timeout=5).status_code == 403


def test_path_traversal_returns_400(bridge_env) -> None:
    handle, *_ = bridge_env
    sess = requests.Session()
    sess.trust_env = False
    r = sess.get(
        f"{handle.url}/file_info?name=../secret.txt",
        headers={"X-Bridge-Token": handle.token},
        timeout=5,
    )
    assert r.status_code == 400


def test_chunked_upload_and_drive_mirror(bridge_env) -> None:
    handle, root_dir, mirror_dir, tmp_path = bridge_env
    src = tmp_path / "payload.bin"
    payload = os.urandom(256 * 1024)
    src.write_bytes(payload)
    expected_sha = hashlib.sha256(payload).hexdigest()

    res = upload_file(handle.url, handle.token, src, chunk_mb=64 / 1024, proxy="")
    assert res["ok"] is True
    assert res["sha256"] == expected_sha
    assert (root_dir / "payload.bin").read_bytes() == payload
    assert (mirror_dir / "payload.bin").read_bytes() == payload
    assert "payload.bin" in check_health(handle.url, handle.token, proxy="")["files"]


def test_resumable_range_download(bridge_env) -> None:
    handle, root_dir, _mirror_dir, tmp_path = bridge_env
    payload = os.urandom(200 * 1024)
    (root_dir / "archive.zip").write_bytes(payload)
    expected_sha = hashlib.sha256(payload).hexdigest()

    out = tmp_path / "downloads" / "archive.zip"
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_name("archive.zip.part")
    part.write_bytes(payload[: 80 * 1024])

    res = download_file(handle.url, handle.token, "archive.zip", out, chunk_mb=32 / 1024, proxy="")
    assert res["ok"] is True
    assert res["sha256"] == expected_sha
    assert not part.exists()
    assert out.read_bytes() == payload


def test_stop_endpoint_shuts_down_server(bridge_env) -> None:
    handle, *_ = bridge_env
    res = stop_bridge(handle.url, handle.token, proxy="")
    assert res == {"ok": True, "stopping": True}
    sess = requests.Session()
    sess.trust_env = False
    with pytest.raises(requests.RequestException):
        sess.get(f"{handle.url}/health", headers={"X-Bridge-Token": handle.token}, timeout=2)
