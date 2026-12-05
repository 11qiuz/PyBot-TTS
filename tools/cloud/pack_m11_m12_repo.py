#!/usr/bin/env python3
"""Package minimal PyBot-TTS repository code + runtime DSP assets for Kaggle M11+M12 scaling.

Stages a clean private Kaggle Dataset bundle at:
  `D:/ZaWu/PyBotTTS/.cache/kaggle_upload/pybot-tts-repo/`
with `dataset-metadata.json` (`id: qiuz11/pybot-tts-repo`, `isPrivate: true`),
excluding `.git`, credentials, `samples*/`, `crossling_data/`, large caches,
and unselected checkpoints.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT_DIR = Path(r"D:\ZaWu\PyBotTTS\.cache\kaggle_upload\pybot-tts-repo")

ALLOWED_EXP_NPZ: frozenset[str] = frozenset(
    {
        "knowledge_sf_native_stage15_ko.npz",
        "knowledge_male_native_stage16.npz",
        "scaled_timbre_field_m8_n30.npz",
        "knowledge_stage7.npz",
        "knowledge_stage7_male.npz",
        "knowledge_en_stage10.npz",
    }
)

SKIP_DIR_NAMES: frozenset[str] = frozenset(
    {
        ".git",
        ".pytest_cache",
        "__pycache__",
        "crossling_data",
        "bznsyp_data",
        "raw_cache",
        "clone_profiles",
        "hq_packs",
    }
)

SKIP_LEGACY_LARGE_FILES: frozenset[str] = frozenset(
    {
        "_zh_feats_cache.pkl",
        "_ssb0502_feats_cache.pkl",
        "bznsyp_index_v15.pkl",
        "gmm_alignments_v12.json",
        "alignments_v14.json",
    }
)

FORBIDDEN_ARCHIVE_SUFFIXES: frozenset[str] = frozenset(
    {".wav", ".flac", ".mp3", ".ogg", ".m4a", ".tar", ".bz2", ".gz", ".zip", ".7z", ".parquet"}
)


def _is_skipped_dir(name: str) -> bool:
    low = name.lower()
    return low in SKIP_DIR_NAMES or low.startswith("samples")


def _should_copy_exp_file(rel: Path, p: Path) -> bool:
    if any(_is_skipped_dir(part) for part in rel.parts[:-1]):
        return False
    name = p.name
    if p.suffix.lower() == ".py":
        return True
    if len(rel.parts) == 3 and rel.parts[1] == "eval_sets" and p.suffix.lower() == ".json":
        return True
    if name in ALLOWED_EXP_NPZ:
        return True
    if len(rel.parts) >= 3 and rel.parts[1] == "multilingual":
        if name.endswith("profile.json") or name.endswith("pool.npz") or (
            name.startswith("prosody_") and p.suffix.lower() == ".npz"
        ):
            return True
    if len(rel.parts) >= 3 and rel.parts[1] == "clone":
        if name.startswith("base_speaker_profile") and (
            name.endswith(".json") or name.endswith("_pool.npz")
        ):
            return True
    return False


def _should_copy_legacy_file(rel: Path, p: Path) -> bool:
    if any(_is_skipped_dir(part) for part in rel.parts[:-1]):
        return False
    name = p.name
    suf = p.suffix.lower()
    if name in SKIP_LEGACY_LARGE_FILES or suf in FORBIDDEN_ARCHIVE_SUFFIXES:
        return False
    if suf == ".pkl" and name != "bznsyp_speaker_assets.pkl":
        return False
    if suf in (".py", ".dict", ".txt", ".json", ".pkl", ".csv", ".tsv"):
        return True
    return False


def _should_copy_webui_file(rel: Path, p: Path) -> bool:
    if any(_is_skipped_dir(part) for part in rel.parts[:-1]):
        return False
    if "kaggle" in p.name.lower() or p.name.startswith("."):
        return False
    return p.suffix.lower() in (".py", ".html", ".css", ".js", ".json")


def _copy_if(src: Path, dst: Path) -> int:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return int(dst.stat().st_size)


def pack_repo_dataset(
    *,
    repo_root: Path = REPO_ROOT,
    out_dir: Path = DEFAULT_OUT_DIR,
    kaggle_username: str = "qiuz11",
    clean_dst: bool = True,
) -> dict[str, Any]:
    """Copy clean PyBot-TTS runtime modules & allowlisted assets into `out_dir`."""
    src_root = Path(repo_root).resolve()
    dst_root = Path(out_dir)
    if clean_dst and dst_root.exists():
        shutil.rmtree(dst_root)
    dst_root.mkdir(parents=True, exist_ok=True)

    n_files = 0
    total_bytes = 0
    counts_by_area: dict[str, int] = {"root": 0, "exp_20_pybot_larynx": 0, "legacy": 0, "pybot_webui": 0}

    # 1. Root entrypoint(s)
    eng_py = src_root / "english_voice.py"
    if eng_py.is_file():
        total_bytes += _copy_if(eng_py, dst_root / "english_voice.py")
        n_files += 1
        counts_by_area["root"] += 1

    # 2. exp_20_pybot_larynx (modules, allowlisted KBs/profiles/pools, eval_sets/*.json)
    exp_dir = src_root / "exp_20_pybot_larynx"
    for p in sorted(exp_dir.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(src_root)
        if _should_copy_exp_file(rel, p):
            total_bytes += _copy_if(p, dst_root / rel)
            n_files += 1
            counts_by_area["exp_20_pybot_larynx"] += 1

    # 3. legacy (DSP runtime dependencies & lexicons, excluding caches/raw corpora)
    leg_dir = src_root / "legacy"
    if leg_dir.is_dir():
        for p in sorted(leg_dir.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(src_root)
            if _should_copy_legacy_file(rel, p):
                total_bytes += _copy_if(p, dst_root / rel)
                n_files += 1
                counts_by_area["legacy"] += 1

    # 4. pybot_webui (excluding clone_profiles/)
    w_dir = src_root / "pybot_webui"
    if w_dir.is_dir():
        for p in sorted(w_dir.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(src_root)
            if _should_copy_webui_file(rel, p):
                total_bytes += _copy_if(p, dst_root / rel)
                n_files += 1
                counts_by_area["pybot_webui"] += 1

    # 5. Kaggle dataset-metadata.json
    ds_meta = {
        "title": "PyBot-TTS Code Repo (M11+M12 Scaling)",
        "id": f"{str(kaggle_username).strip()}/pybot-tts-repo",
        "licenses": [{"name": "other"}],
        "isPrivate": True,
    }
    meta_p = dst_root / "dataset-metadata.json"
    tmp_m = meta_p.with_suffix(".json.tmp")
    tmp_m.write_text(json.dumps(ds_meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_m, meta_p)
    total_bytes += int(meta_p.stat().st_size)

    return {
        "schema": "m11_m12_repo_pack_v1",
        "dataset_id": ds_meta["id"],
        "isPrivate": True,
        "out_dir": str(dst_root),
        "n_files": n_files,
        "total_mb": round(total_bytes / (1024.0 * 1024.0), 3),
        "counts_by_area": counts_by_area,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--kaggle-username", type=str, default="qiuz11")
    ap.add_argument("--no-clean", action="store_true")
    args = ap.parse_args(argv)

    summary = pack_repo_dataset(
        out_dir=args.out_dir,
        kaggle_username=args.kaggle_username,
        clean_dst=not args.no_clean,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
