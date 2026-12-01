#!/usr/bin/env python3
"""Download JSUT basic5000 Parquet, r9y9/jsut-lab alignments, and JVNV multi-speaker JA Parquet."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

CACHE_ROOT = Path(r"D:\ZaWu\PyBotTTS\.cache\ja_corpora")

JSUT_SHARDS = [
    (
        f"default_test_{i:02d}_{i:04d}.parquet",
        f"https://hf-mirror.com/datasets/japanese-asr/ja_asr.jsut_basic5000/resolve/refs%2Fconvert%2Fparquet/default/test/{i:04d}.parquet",
        f"https://huggingface.co/datasets/japanese-asr/ja_asr.jsut_basic5000/resolve/refs%2Fconvert%2Fparquet/default/test/{i:04d}.parquet",
    )
    for i in range(4)
]

JVNV_SHARDS = [
    (
        f"default_test_{i:02d}_{i:04d}.parquet",
        f"https://hf-mirror.com/datasets/asahi417/jvnv-emotional-speech-corpus/resolve/refs%2Fconvert%2Fparquet/default/test/{i:04d}.parquet",
        f"https://huggingface.co/datasets/asahi417/jvnv-emotional-speech-corpus/resolve/refs%2Fconvert%2Fparquet/default/test/{i:04d}.parquet",
    )
    for i in range(5)
]

JSUT_LAB_RAW_URL = "https://github.com/r9y9/jsut-lab/archive/refs/heads/master.zip"
JSUT_LAB_GHPROXY_URL = f"https://gh-proxy.com/{JSUT_LAB_RAW_URL}"


def _curl_download_with_retries(
    url_direct: str,
    url_fallback: str | None,
    dest: Path,
    *,
    proxy: str | None = None,
    attempts: int = 3,
    max_time_s: int = 480,
) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[skip] {dest.name} ({dest.stat().st_size:,} B)", flush=True)
        return
    tmp = dest.with_suffix(dest.suffix + ".part")

    routes: list[tuple[str, bool, bool]] = [(url_direct, True, True)]
    if url_fallback and proxy:
        routes.append((url_fallback, False, False))

    last_err: str = ""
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


def _extract_jsut_lab(lab_zip: Path, lab_dir: Path) -> None:
    lab_dir.mkdir(parents=True, exist_ok=True)
    extracted_lab = 0
    with zipfile.ZipFile(lab_zip, "r") as zf:
        for info in zf.infolist():
            norm = info.filename.replace("\\", "/")
            if info.is_dir():
                continue
            if "/basic5000/lab/" in norm and norm.endswith(".lab"):
                out_path = lab_dir / Path(norm).name
                if not out_path.exists():
                    out_path.write_bytes(zf.read(info))
                    extracted_lab += 1
    all_labs = sorted(lab_dir.glob("*.lab"))
    print(
        f"[lab] extracted +{extracted_lab} .lab; total .lab={len(all_labs)} "
        f"({all_labs[0].name if all_labs else None}..{all_labs[-1].name if all_labs else None})",
        flush=True,
    )


def _jvnv_regular_counts(jvnv_dir: Path) -> tuple[Counter[str], Counter[tuple[str, str]]]:
    tot: Counter[str] = Counter()
    by_ses: Counter[tuple[str, str]] = Counter()
    for p in sorted(jvnv_dir.glob("*.parquet")):
        tbl = pq.read_table(p, columns=["speaker_id", "session"])
        for spk, ses in zip(tbl["speaker_id"].to_pylist(), tbl["session"].to_pylist()):
            tot[str(spk)] += 1
            by_ses[(str(spk), str(ses))] += 1
    return tot, by_ses


def _inspect_jsut(jsut_dir: Path) -> None:
    files = sorted(jsut_dir.glob("*.parquet"))
    print(f"\n=== JSUT basic5000: {len(files)} parquet file(s) ===", flush=True)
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


def _inspect_jvnv(jvnv_dir: Path) -> None:
    files = sorted(jvnv_dir.glob("*.parquet"))
    print(f"\n=== JVNV multi-speaker: {len(files)} parquet file(s) ===", flush=True)
    total_rows = 0
    dist: Counter[tuple[str, str, str]] = Counter()
    for p in files:
        pf = pq.ParquetFile(p)
        total_rows += pf.metadata.num_rows
        meta = pq.read_table(p, columns=["speaker_id", "style", "session"])
        for spk, sty, ses in zip(
            meta["speaker_id"].to_pylist(),
            meta["style"].to_pylist(),
            meta["session"].to_pylist(),
        ):
            dist[(str(spk), str(sty), str(ses))] += 1
    print(f"Total rows: {total_rows}", flush=True)
    by_spk: Counter[str] = Counter()
    by_spk_ses: Counter[tuple[str, str]] = Counter()
    for (spk, _sty, ses), n in dist.items():
        by_spk[spk] += n
        by_spk_ses[(spk, ses)] += n
    print(f"By speaker_id: {dict(sorted(by_spk.items()))}", flush=True)
    print(f"By (speaker_id, session): {dict(sorted(by_spk_ses.items()))}", flush=True)
    print(f"Sample (speaker, style, session): {sorted(dist.items())[:24]}", flush=True)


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
    args = ap.parse_args()

    cache_root: Path = args.cache_root
    jsut_dir = cache_root / "jsut_parquet"
    jvnv_dir = cache_root / "multi_ja_parquet"
    lab_zip = cache_root / "jsut-lab-master.zip"
    lab_dir = cache_root / "jsut_lab"
    jsut_dir.mkdir(parents=True, exist_ok=True)
    jvnv_dir.mkdir(parents=True, exist_ok=True)

    # Remove any leftover 0-byte .part files
    for p in list(jsut_dir.glob("*.part")) + list(jvnv_dir.glob("*.part")):
        if p.stat().st_size == 0:
            p.unlink()
            print(f"[clean] removed 0B {p.name}", flush=True)

    if not args.skip_download:
        for fname, url_dir, url_fb in JSUT_SHARDS:
            _curl_download_with_retries(url_dir, url_fb, jsut_dir / fname, proxy=args.proxy)

        _curl_download_with_retries(JSUT_LAB_GHPROXY_URL, JSUT_LAB_RAW_URL, lab_zip, proxy=args.proxy)

        for fname, url_dir, url_fb in JVNV_SHARDS:
            _curl_download_with_retries(url_dir, url_fb, jvnv_dir / fname, proxy=args.proxy)
            tot, by_ses = _jvnv_regular_counts(jvnv_dir)
            print(f"[jvnv] speaker totals={dict(sorted(tot.items()))}, by_ses={dict(sorted(by_ses.items()))}", flush=True)
            if all(by_ses.get((spk, "regular"), 0) >= 24 for spk in ("F1", "F2", "M1", "M2")) or all(
                tot.get(spk, 0) >= 40 for spk in ("F1", "F2", "M1", "M2")
            ):
                # Prefer waiting until all 4 speakers have >= 24 regular utterances if possible; cap at 3 shards if needed
                if all(by_ses.get((spk, "regular"), 0) >= 24 for spk in ("F1", "F2", "M1", "M2")):
                    print("[jvnv] all 4 speakers have >= 24 regular utterances; stopping early", flush=True)
                    break

    _extract_jsut_lab(lab_zip, lab_dir)
    _inspect_jsut(jsut_dir)
    _inspect_jvnv(jvnv_dir)


if __name__ == "__main__":
    main()
