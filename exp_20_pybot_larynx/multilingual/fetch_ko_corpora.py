#!/usr/bin/env python3
"""Download Bingsu/KSS_Dataset Parquet shards and kresnik/zeroth_korean test Parquet."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import pyarrow.parquet as pq

CACHE_ROOT = Path(r"D:\ZaWu\PyBotTTS\.cache\ko_corpora")

KSS_API_MIRROR = "https://hf-mirror.com/api/datasets/Bingsu/KSS_Dataset/parquet/default/train"
KSS_API_ORIG = "https://huggingface.co/api/datasets/Bingsu/KSS_Dataset/parquet/default/train"
ZEROTH_API_MIRROR = "https://hf-mirror.com/api/datasets/kresnik/zeroth_korean/parquet/default/test"
ZEROTH_API_ORIG = "https://huggingface.co/api/datasets/kresnik/zeroth_korean/parquet/default/test"


def _fetch_json_via_curl(url_mirror: str, url_orig: str, *, proxy: str | None) -> Any:
    routes: list[tuple[str, bool]] = [(url_mirror, True)]
    if url_orig and proxy:
        routes.append((url_orig, False))
    elif url_orig:
        routes.append((url_orig, True))

    last_err = ""
    for url, noproxy in routes:
        cmd = [
            "curl.exe",
            "-fsSL",
            "-A",
            "Mozilla/5.0",
            "--connect-timeout",
            "20",
            "--max-time",
            "60",
        ]
        if noproxy:
            cmd.extend(["--noproxy", "*"])
        elif proxy:
            cmd.extend(["-x", proxy])
        cmd.append(url)
        res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if res.returncode == 0 and res.stdout.strip():
            return json.loads(res.stdout)
        last_err = f"url={url} rc={res.returncode} stderr={res.stderr.strip()}"
        print(f"[warn] API query failed ({last_err})", flush=True)
    raise RuntimeError(f"Could not fetch dataset parquet list: {last_err}")


def _extract_urls(obj: Any) -> list[str]:
    if isinstance(obj, list):
        return [str(u) for u in obj if str(u).startswith("http")]
    if isinstance(obj, dict):
        out: list[str] = []
        for v in obj.values():
            out.extend(_extract_urls(v))
        return out
    return []


def _to_mirror_and_orig(url: str) -> tuple[str, str]:
    import re as _re

    m = _re.match(
        r"^https://(?:hf-mirror\.com|huggingface\.co)/api/datasets/([^/]+/[^/]+)/parquet/([^/]+)/([^/]+)/(\d+)\.parquet$",
        url.strip(),
    )
    if m:
        repo, cfg, split, idx_s = m.groups()
        mirror_url = (
            f"https://hf-mirror.com/datasets/{repo}/resolve/refs%2Fconvert%2Fparquet/"
            f"{cfg}/{split}/{int(idx_s):04d}.parquet"
        )
        return mirror_url, url
    if "hf-mirror.com" in url:
        return url, url.replace("https://hf-mirror.com/", "https://huggingface.co/")
    if "huggingface.co" in url:
        return url.replace("https://huggingface.co/", "https://hf-mirror.com/"), url
    return url, url


def _curl_download_with_retries(
    url_direct: str,
    url_fallback: str | None,
    dest: Path,
    *,
    proxy: str | None = None,
    attempts: int = 3,
    max_time_s: int = 600,
) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[skip] {dest.name} ({dest.stat().st_size:,} B)", flush=True)
        return
    tmp = dest.with_suffix(dest.suffix + ".part")

    routes: list[tuple[str, bool, bool]] = [(url_direct, True, True)]
    if url_fallback and proxy:
        routes.append((url_fallback, False, False))

    last_err = ""
    for attempt in range(1, attempts + 1):
        for url, noproxy, ipv4 in routes:
            if tmp.exists() and tmp.stat().st_size == 0:
                tmp.unlink()
            cmd = [
                "curl.exe",
                "-fL",
                "-A",
                "Mozilla/5.0",
                "--connect-timeout",
                "20",
                "--speed-limit",
                "16384",
                "--speed-time",
                "25",
                "--max-time",
                str(max_time_s),
                "-sS",
                "-o",
                str(tmp),
            ]
            if tmp.exists() and tmp.stat().st_size > 0:
                cmd.extend(["-C", "-"])
            if ipv4:
                cmd.append("-4")
            if noproxy:
                cmd.extend(["--noproxy", "*"])
            elif proxy:
                cmd.extend(["-x", proxy])
            cmd.append(url)
            route_lbl = "hf-mirror/direct" if noproxy else f"proxy({proxy})"
            print(f"[get attempt {attempt}/{attempts} {route_lbl}] {dest.name} <- {url}", flush=True)
            t0 = time.time()
            res = subprocess.run(cmd, capture_output=True, text=True)
            dt = time.time() - t0
            if res.returncode == 0 and tmp.exists() and tmp.stat().st_size > 0:
                tmp.replace(dest)
                mbps = dest.stat().st_size / max(dt, 0.1) / (1024 * 1024)
                print(f"[ok]   {dest.name} ({dest.stat().st_size:,} B in {dt:.1f}s, {mbps:.2f} MB/s)", flush=True)
                return
            sz = tmp.stat().st_size if tmp.exists() else 0
            last_err = f"rc={res.returncode} part_bytes={sz} stderr={res.stderr.strip()}"
            print(f"[warn] {dest.name} failed ({last_err})", flush=True)
            if sz == 0 and tmp.exists():
                tmp.unlink()
    raise RuntimeError(f"Failed to download {dest.name}: {last_err}")


def _inspect_kss(kss_dir: Path) -> int:
    files = sorted(kss_dir.glob("*.parquet"))
    print(f"\n=== KSS Dataset: {len(files)} parquet file(s) ===", flush=True)
    total_rows = 0
    sample_row: dict[str, Any] | None = None
    for idx, p in enumerate(files):
        pf = pq.ParquetFile(p)
        total_rows += pf.metadata.num_rows
        if idx == 0:
            print("Schema:", flush=True)
            print(pf.schema_arrow, flush=True)
            tbl = pf.read_row_group(0)
            row = {col: tbl[col][0].as_py() for col in tbl.column_names}
            audio = row.get("audio")
            if isinstance(audio, dict):
                row["audio"] = {
                    "path": audio.get("path"),
                    "bytes": f"<{len(audio.get('bytes') or b'')} bytes>",
                }
            sample_row = row
    print(f"Total rows: {total_rows}", flush=True)
    if sample_row is not None:
        print(f"Sample row[0]: {json.dumps(sample_row, ensure_ascii=False)}", flush=True)
    return total_rows


def _inspect_zeroth(zeroth_dir: Path) -> None:
    files = sorted(zeroth_dir.glob("*.parquet"))
    print(f"\n=== Zeroth-Korean test: {len(files)} parquet file(s) ===", flush=True)
    total_rows = 0
    by_spk: Counter[str] = Counter()
    for idx, p in enumerate(files):
        pf = pq.ParquetFile(p)
        total_rows += pf.metadata.num_rows
        if idx == 0:
            print("Schema:", flush=True)
            print(pf.schema_arrow, flush=True)
        meta = pq.read_table(p, columns=["speaker_id"])
        for spk in meta["speaker_id"].to_pylist():
            by_spk[str(spk)] += 1
    print(f"Total rows: {total_rows}, speakers ({len(by_spk)}): {dict(sorted(by_spk.items()))}", flush=True)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-root", type=Path, default=CACHE_ROOT)
    ap.add_argument(
        "--proxy",
        type=str,
        default=os.environ.get("HTTPS_PROXY") or os.environ.get("HTTP_PROXY") or "http://127.0.0.1:7892",
    )
    ap.add_argument("--skip-download", action="store_true")
    ap.add_argument("--min-kss-rows", type=int, default=5500)
    args = ap.parse_args()

    cache_root: Path = args.cache_root
    kss_dir = cache_root / "kss_parquet"
    zeroth_dir = cache_root / "zeroth_test_parquet"
    kss_dir.mkdir(parents=True, exist_ok=True)
    zeroth_dir.mkdir(parents=True, exist_ok=True)

    for p in list(kss_dir.glob("*.part")) + list(zeroth_dir.glob("*.part")):
        if p.stat().st_size == 0:
            p.unlink()

    if not args.skip_download:
        kss_urls = _extract_urls(_fetch_json_via_curl(KSS_API_MIRROR, KSS_API_ORIG, proxy=args.proxy))
        if not kss_urls:
            raise RuntimeError("Empty parquet shard list for Bingsu/KSS_Dataset")
        print(f"[kss] Found {len(kss_urls)} shard URL(s)", flush=True)

        # Always keep last shard for tail held-out split; download prefix shards until >= min_kss_rows or <= 8 shards
        selected_indices: list[int] = []
        last_idx = len(kss_urls) - 1
        u_last_dir, u_last_orig = _to_mirror_and_orig(kss_urls[last_idx])
        last_dest = kss_dir / f"default_train_{last_idx:04d}.parquet"
        _curl_download_with_retries(u_last_dir, u_last_orig, last_dest, proxy=args.proxy)
        selected_indices.append(last_idx)
        rows_acc = pq.ParquetFile(last_dest).metadata.num_rows

        for i in range(last_idx):
            dest = kss_dir / f"default_train_{i:04d}.parquet"
            u_dir, u_orig = _to_mirror_and_orig(kss_urls[i])
            _curl_download_with_retries(u_dir, u_orig, dest, proxy=args.proxy)
            selected_indices.append(i)
            rows_acc += pq.ParquetFile(dest).metadata.num_rows
            total_gb = sum(f.stat().st_size for f in kss_dir.glob("*.parquet")) / (1024.0 ** 3)
            print(f"[kss] Downloaded {len(selected_indices)}/{len(kss_urls)} shards, rows={rows_acc}, size={total_gb:.2f} GB", flush=True)
            if rows_acc >= args.min_kss_rows:
                print("[kss] Reached sufficient training rows + held-out tail shard; stopping early", flush=True)
                break

        z_urls = _extract_urls(_fetch_json_via_curl(ZEROTH_API_MIRROR, ZEROTH_API_ORIG, proxy=args.proxy))
        if not z_urls:
            raise RuntimeError("Empty parquet shard list for kresnik/zeroth_korean")
        print(f"[zeroth] Found {len(z_urls)} shard URL(s)", flush=True)
        for i, url in enumerate(z_urls):
            u_dir, u_orig = _to_mirror_and_orig(url)
            _curl_download_with_retries(u_dir, u_orig, zeroth_dir / f"default_test_{i:04d}.parquet", proxy=args.proxy)

    _inspect_kss(kss_dir)
    _inspect_zeroth(zeroth_dir)


if __name__ == "__main__":
    main()
